"""King-relative value distillation from recorded teacher action scores.

Parent-player engine scores become NEGATIVE values for the resulting child
player. These are supervised search-score proxies, NEVER terminal RL outcomes.
No engine or external weights are invoked by the trained evaluator.
"""
import argparse
from collections import Counter
from copy import deepcopy
import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import chess
import numpy as np
import torch

from chess_app.grammar import parse_challenge
from chess_app.mcts.accumulator_value import AccumulatorValueNet,feature_ids
from chess_app.mcts.engine_teacher import board_group
from chess_app.mcts.extensive_state import atomic_json
from chess_app.mcts.run_budget import RunBudget
from chess_app.mcts.search import board_score
from chess_app.rl.observations import (encode_observation,OBSERVATION_VERSION,
    MAX_REWARD_MACHINE_RULES,REWARD_MACHINE_FEATURES)


EMPTY=parse_challenge("CHALLENGE()")


def score_proxy(cp,scale):
    """Bounded teacher score; retain ordering among recorded forced mates.

    engine_teacher stores Mate(n) as +/- (32000 - n). A plain tanh would
    collapse all those values to +/-1, discarding conversion guidance.
    Nonmate scores stay below .9; forced-mate proxies occupy (.9,1].
    """
    if abs(cp)>=31000:
        distance=max(0.,32000-abs(cp))
        return math.copysign(.9+.1*math.exp(-distance/16.),cp)
    return .9*math.tanh(cp/scale)


def observation(board,color):
    # All samples here are ordinary and nonterminal. Use the public encoder,
    # retaining board-stack repetition and exact clock/castling metadata.
    return encode_observation(SimpleNamespace(board=lambda:board,turn=board.turn,
        challenged_color=color,challenge=EMPTY,history=(),challenge_progress=(),
        challenge_failed=False,challenge_satisfied=True))


def restored_board(row):
    board=chess.Board(row["initial_fen"])
    for uci in row["history"]:
        board.push_uci(uci)
    return board


def generate(manifests,output,*,cp_scale=400.,seconds=3600.,maximum_roots=0):
    if output.exists():
        raise FileExistsError("Value dataset output must be new")
    entries=[]
    inputs={}
    for path in manifests:
        document=json.loads(path.read_text())
        inputs[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        entries.extend(row for row in document["positions_index"] if row.get("scores_cp"))
    if any(parse_challenge(row["grammar"]).rules for row in entries):
        raise ValueError("Ordinary engine scores cannot label custom-rule child states")
    if any(row["split"] not in ("train","validation") for row in entries):
        raise ValueError("Only train/validation teacher roots may be distilled; test data is excluded")
    entries.sort(key=lambda row:row.get("depth_min",0),reverse=True)
    if maximum_roots:
        entries=entries[:maximum_roots]
    output.parent.mkdir(parents=True,exist_ok=True)
    reserved={row["board_group"] for row in entries if row["split"]=="validation"}
    # Reserve all validation descendants before admitting ANY training child.
    with RunBudget(seconds) as budget:
        for row in entries:
            if budget.training_done:
                raise RuntimeError("Value split reservation exceeded budget; no partial split used")
            if row["split"]!="validation":
                continue
            board=restored_board(row)
            for move in row["scores_cp"]:
                board.push_uci(move);reserved.add(board_group(board));board.pop()
        whites,blacks,metadata,globals_,targets,heuristics,splits,roots=[],[],[],[],[],[],[],[]
        seen=set()
        excluded=Counter()
        started=perf_counter()
        # Validation first prevents a training duplicate from taking precedence.
        ordered=sorted(enumerate(entries),key=lambda pair:pair[1]["split"]!="validation")
        for processed,(root,row) in enumerate(ordered,1):
            if budget.training_done:
                raise RuntimeError("Value generation exceeded budget; partial evidence preserved")
            board=restored_board(row)
            for move,cp in row["scores_cp"].items():
                if not math.isfinite(cp):
                    raise ValueError("Nonfinite recorded engine score")
                board.push_uci(move)
                key=board_group(board)
                if board.is_game_over(claim_draw=False):
                    excluded["terminal_children"]+=1
                elif key in seen or (row["split"]=="train" and key in reserved):
                    excluded["duplicate_or_reserved"]+=1
                else:
                    seen.add(key)
                    ids=[sorted(feature_ids(board,color,king_relative=True)) for color in (True,False)]
                    if len(ids[0])>32:
                        raise ValueError("Unexpected ordinary piece count")
                    padded=[np.pad(np.asarray(i,dtype=np.int32),(0,32-len(i)),constant_values=-1) for i in ids]
                    obs=observation(board,row["challenged_color"])
                    whites.append(padded[0]);blacks.append(padded[1]);metadata.append(obs["metadata"])
                    globals_.append(obs["rm_global"])
                    targets.append(-score_proxy(cp,cp_scale))
                    heuristics.append(math.tanh(board_score(board,board.turn)/8.))
                    splits.append(row["split"]=="validation");roots.append(root)
                board.pop()
            if processed%128==0:
                progress={"phase":"generating_child_value_data","roots":processed,
                    "positions":len(targets),"seconds":perf_counter()-started,
                    "rl_verified":False,"playing_strength_validated":False}
                atomic_json(output.parent/"progress.json",progress)
                print("CHILD VALUES",json.dumps(progress),flush=True)
    if not targets or not any(splits) or all(splits):
        raise ValueError("Child value corpus requires nonempty disjoint splits")
    report={"format":"king-relative-teacher-child-values-v1","positions":len(targets),
        "validation_positions":sum(splits),"train_positions":len(splits)-sum(splits),
        "roots":len(entries),"excluded":dict(excluded),"input_sha256":inputs,
        "target":"Negative parent-actor score proxy: .9*tanh(cp/cp_scale), with distance-sensitive mate band (.9,1]; child side to move",
        "cp_scale":cp_scale,"observation_version":OBSERVATION_VERSION,
        "split":"Original root episode split; all validation roots/children reserved by board, train duplicates excluded",
        "terminal_children":"Excluded: search uses the exact controller result rather than a network at terminal nodes",
        "supervision":"Recorded engine search-score proxy, not terminal RL outcomes",
        "rl_verified":False,"playing_strength_validated":False}
    with output.open("xb") as stream:
        np.savez_compressed(stream,white=np.asarray(whites),black=np.asarray(blacks),
            metadata=np.asarray(metadata),rm_global=np.asarray(globals_),values=np.asarray(targets,dtype=np.float32),
            heuristic=np.asarray(heuristics,dtype=np.float32),validation=np.asarray(splits),
            root=np.asarray(roots,dtype=np.int32),report=np.asarray(json.dumps(report)))
    atomic_json(output.parent/"data-report.json",report)
    return report


def predictions(model,data,indices,device):
    white=torch.as_tensor(data["white"][indices],device=device,dtype=torch.long)
    black=torch.as_tensor(data["black"][indices],device=device,dtype=torch.long)
    observations={"metadata":torch.as_tensor(data["metadata"][indices],device=device),
        "reward_machine":torch.zeros(len(indices),MAX_REWARD_MACHINE_RULES,REWARD_MACHINE_FEATURES,device=device),
        "rm_global":torch.as_tensor(data["rm_global"][indices],device=device)}
    return model.finish(observations,model.accumulate_ids(white),model.accumulate_ids(black))


def fit(data_path,output,*,device="cpu",width=128,updates=8192,batch_size=512,learning_rate=3e-4,
        check_every=256,patience=6,seconds=3600.,seed=2306000000):
    if output.exists():
        raise FileExistsError("Value fit output must be new")
    with np.load(data_path,allow_pickle=False) as archive:
        data={k:archive[k] for k in archive.files if k!="report"}
        report=json.loads(str(archive["report"].item()))
    if report.get("observation_version")!=OBSERVATION_VERSION:
        raise ValueError("Child value observation schema differs")
    train=np.flatnonzero(~data["validation"]);validation=np.flatnonzero(data["validation"])
    if not len(train) or not len(validation):
        raise ValueError("Value fitting requires both splits")
    output.mkdir(parents=True)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=AccumulatorValueNet(width=width,king_relative=True,factorized=True,normalize_context=True).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=1e-5)
    best,best_step,best_loss=None,0,float("inf")
    history=[]
    started=perf_counter()
    configuration={"width":width,"king_relative":True,"grammar_features":False,
        "head":"scalar","parameterization":"direct","factorized":False,"normalize_context":True}

    def save_value(path,state):
        # Fold the virtual piece-square factor into every king bucket so the
        # deployed evaluator pays no extra factorization cost.
        folded={key:value for key,value in state.items() if key!="shared_pieces.weight"}
        folded["pieces.weight"]=state["pieces.weight"]+state["shared_pieces.weight"].repeat(64,1)
        with path.open("xb") as stream:
            torch.save({"format":"experimental-piece-square-value-v1","width":width,
                "configuration":{k:v for k,v in configuration.items() if k!="width"},
                "state_dict":folded,"target":"teacher_child_cp_proxy",
                "rl_verified":False,"playing_strength_validated":False},stream)

    @torch.inference_mode()
    def measure(indices):
        model.eval()
        total=0.
        for offset in range(0,len(indices),batch_size):
            chunk=indices[offset:offset+batch_size]
            values=predictions(model,data,chunk,device)
            total+=float((values-values.new_tensor(data["values"][chunk])).square().sum())
        return total/len(indices)

    def evaluate(step):
        nonlocal best,best_step,best_loss
        loss=measure(validation)
        if loss<best_loss:
            best_loss,best_step=loss,step
            best=deepcopy(model.state_dict())
            save_value(output/f"checkpoint-{step:06d}.pt",best)
        record={"step":step,"seconds":perf_counter()-started,"validation_mse":loss,
            "training_probe_mse":measure(train[:min(4096,len(train))])}
        history.append(record)
        atomic_json(output/"progress.json",{"phase":"supervised_nnue_distillation",**record,
            "rl_verified":False,"playing_strength_validated":False})
        atomic_json(output/"history.json",history)
        print("NNUE DISTILL",json.dumps(record),flush=True)

    atomic_json(output/"configuration.json",{"architecture":configuration,"data_report":report,
        "data_sha256":hashlib.sha256(data_path.read_bytes()).hexdigest(),"updates_requested":updates,
        "batch_size":batch_size,"learning_rate":learning_rate,"seed":seed,"target":"supervised bounded CP proxy",
        "training_feature_factorization":True,
        "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    evaluate(0)
    count=0
    with RunBudget(seconds) as budget:
        for step in range(1,updates+1):
            if budget.training_done:
                break
            model.train()
            indices=rng.choice(train,size=batch_size,replace=True)
            values=predictions(model,data,indices,device)
            loss=(values-values.new_tensor(data["values"][indices])).square().mean()
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite NNUE distillation loss")
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step();count=step
            if step%check_every==0 or step==updates:
                evaluate(step)
                if step-best_step>=patience*check_every:
                    break
    model.load_state_dict(best)
    save_value(output/"value.pt",model.state_dict())
    predicted=[]
    with torch.inference_mode():
        for offset in range(0,len(validation),batch_size):
            predicted.extend(predictions(model,data,validation[offset:offset+batch_size],device).cpu().tolist())
    roots=data["root"][validation]
    estimates=np.asarray(predicted)
    neural_agreement=[];heuristic_agreement=[]
    for root in np.unique(roots):
        mask=roots==root
        targets=data["values"][validation[mask]]
        if len(targets)<2 or np.ptp(targets)<.1:
            continue
        best_target=targets.min()+1e-4
        neural_agreement.append(targets[estimates[mask].argmin()]<=best_target)
        heuristic_agreement.append(targets[data["heuristic"][validation[mask]].argmin()]<=best_target)
    summary={"best_step":best_step,"optimizer_updates":count,"validation_mse":measure(validation),
        "train_mse":measure(train),"heuristic_validation_mse":float(np.mean((data["heuristic"][validation]-data["values"][validation])**2)),
        "zero_validation_mse":float(np.mean(data["values"][validation]**2)),"seconds":perf_counter()-started,
        "supervised_verified":count>0 and best_step>0 and best_loss<history[0]["validation_mse"]-1e-4,
        "teacher_child_ranking":{"roots":len(neural_agreement),
            "neural_best_move_agreement":float(np.mean(neural_agreement)) if neural_agreement else None,
            "heuristic_best_move_agreement":float(np.mean(heuristic_agreement)) if heuristic_agreement else None,
            "scope":"Available scored children only, roots with >=0.1 target span; not a complete playing policy or strength measurement"},
        "rl_verified":False,"playing_strength_validated":False,
        "scope":"Supervised fitting of recorded engine child scores. Requires fresh MCTS playing checks; not outcome calibration or Elo"}
    atomic_json(output/"summary.json",summary)
    atomic_json(output/"progress.json",{"phase":"stopped",**summary})
    with (output/"metrics.csv").open("x",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,action="append")
    parser.add_argument("--data",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--width",type=int,default=128)
    parser.add_argument("--updates",type=int,default=8192)
    parser.add_argument("--batch-size",type=int,default=512)
    parser.add_argument("--check-every",type=int,default=256)
    parser.add_argument("--patience",type=int,default=6)
    parser.add_argument("--learning-rate",type=float,default=3e-4)
    parser.add_argument("--cp-scale",type=float,default=400.)
    parser.add_argument("--seconds",type=float,default=3600.)
    parser.add_argument("--generation-seconds",type=float,default=3600.)
    parser.add_argument("--threads",type=int,default=2)
    args=parser.parse_args(argv)
    if args.output.exists():raise FileExistsError("Value distillation root must be new")
    if min(args.width,args.updates,args.batch_size,args.check_every,args.patience,args.learning_rate,
           args.cp_scale,args.seconds,args.generation_seconds,args.threads)<=0:
        parser.error("Counts and budgets must be positive")
    if args.data is None and not args.manifest:
        parser.error("Supply --data or --manifest")
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True)
    data=args.data or args.output/"children.npz"
    if args.data is None:
        generate(args.manifest,data,cp_scale=args.cp_scale,seconds=args.generation_seconds)
    summary=fit(data,args.output/"fit",device=args.device,width=args.width,updates=args.updates,
        batch_size=args.batch_size,learning_rate=args.learning_rate,check_every=args.check_every,
        patience=args.patience,seconds=args.seconds)
    print(json.dumps(summary),flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
