"""Bounded offline ablations from preserved trajectories; no automatic strength claims.

Each run is create-only. Episode splits are stable, game-disjoint development
splits. Calibration is diagnostic only and is not optimized or used for selection.
"""
import argparse
from collections import defaultdict
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import torch

from chess_app.mcts_training.accumulator_value import AccumulatorValueNet
from chess_app.mcts_training.extensive_state import atomic_json
from chess_app.mcts_training.network import load_checkpoint, save_checkpoint, tensor_batch
from chess_app.mcts_training.pretrain import load_corpus, measure
from chess_app.mcts_training.train import sample_predictions
from chess_app.mcts_training.training_audit import describe, load_games, split_games


def policy_loss(model, samples, device):
    logits, value, mask, targets = sample_predictions(model, samples, device)
    logp = logits.masked_fill(~mask, -1e9).log_softmax(1)
    ce = -(targets*logp).sum(1).mean()
    entropy = -(targets*targets.clamp_min(1e-30).log()).sum(1).mean()
    return ce, (ce-entropy), value, logp, targets


def metrics(model, games, *, device="cpu", sparse=None):
    groups = defaultdict(list)
    model.eval()
    if sparse is not None:
        sparse.eval()
    with torch.inference_mode():
        for game in games:
            pairs = [(s,m) for s,m in game["samples"] if s.value is not None]
            if not pairs:
                continue
            samples = [s for s,_ in pairs]
            _, kl, values, logp, target = policy_loss(model, samples, device)
            if sparse is not None:
                values = sparse(tensor_batch([s.observation for s in samples], device))
            target_value = values.new_tensor([s.value for s in samples])
            heuristic = values.new_tensor([s.base_value for s in samples])
            rows = {"value_mse": (values-target_value).square(),
                "heuristic_mse": (heuristic-target_value).square(),
                "zero_mse": target_value.square(), "mean_abs_prediction": values.abs(),
                "policy_kl": (target*(target.clamp_min(1e-30).log()-logp)).sum(1)}
            bands = {"all": list(range(len(pairs)))}
            for i, (_, metadata) in enumerate(pairs):
                band = "opening" if metadata["ply"] < 40 else "middle" if metadata["ply"] < 100 else "late"
                bands.setdefault(band, []).append(i)
                if metadata["remaining"] <= 32:
                    bands.setdefault("last32", []).append(i)
                bands.setdefault("full_start" if metadata["full_start"] else "curriculum", []).append(i)
            for band, indices in bands.items():
                groups[band].append({key: float(values[indices].mean()) for key,values in rows.items()})
    return {band: {"games": len(rows), **{key: sum(row[key] for row in rows)/len(rows)
            for key in rows[0]}} for band, rows in groups.items()}


def batch_games(games, rng, size):
    # Equal games, then uniform positions; no repeated tail mixture.
    return [rng.choice(rng.choice(games)["samples"])[0] for _ in range(size)]


def teacher_metrics(model,samples,*,device,sparse=None):
    result=measure(model,samples,device=device)
    if sparse is not None:
        squared=0.
        sparse.eval()
        with torch.inference_mode():
            for offset in range(0,len(samples),128):
                batch=samples[offset:offset+128]
                values=sparse(tensor_batch([s.observation for s in batch],device))
                squared+=float((values-values.new_tensor([s.value for s in batch])).square().sum())
        result["value_mse"]=squared/len(samples)
        result["objective"]=result["policy_kl"]+result["value_mse"]
        result["value_source"]="independent accumulator network"
    return result


def fit_variant(args, name, train, validation, teacher_train, teacher_validation):
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    model,_ = load_checkpoint(args.run/"initial.pt", device=args.device)
    reference = deepcopy(model).eval()
    supervised_only=name=="teacher_value_only"
    independent = name.startswith(("sparse","wdl","value_only","residual")) or name=="teacher_refine" or supervised_only
    sparse = AccumulatorValueNet(grammar_features=name.startswith(("wdl","value_only","residual")) or name=="teacher_refine" or supervised_only,
        head="wdl" if name.startswith("wdl") or name=="teacher_refine" or supervised_only else "scalar",
        parameterization="heuristic_residual" if name.startswith("residual") else "direct").to(args.device) if independent else None
    value_only = "value_only" in name
    if name != "joint_uniform":
        for p in model.parameters():
            p.requires_grad_(False)
        if not value_only:
            for p in model.move_head.parameters():
                p.requires_grad_(True)
        if name=="teacher_refine":
            for key,p in model.named_parameters():
                p.requires_grad_(not key.startswith("value."))
        if sparse is None:
            for p in model.value.parameters():
                p.requires_grad_(True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    if sparse is not None:
        parameters += list(sparse.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=1e-4)
    anchored = name in ("anchored_heads", "sparse_outcomes", "sparse_mixed") or independent
    best, best_score, best_step = None, float("inf"), 0
    directory = args.output/name
    directory.mkdir()
    history = []
    start = perf_counter()

    def evaluate(step):
        nonlocal best,best_score,best_step
        reserved = metrics(model, validation, device=args.device, sparse=sparse)
        imitation = teacher_metrics(model, teacher_validation, device=args.device,sparse=sparse)
        score = reserved["all"]["value_mse"]+imitation["policy_kl"]
        if supervised_only:
            score=imitation["objective"]
        elif name!="teacher_refine":
            score+=reserved["all"]["policy_kl"]
        if getattr(args,'selection','joint')=='policy':
            score=imitation['policy_kl']+reserved['all']['policy_kl']
        row = {"step": step, "seconds": perf_counter()-start, "objective": score,
            "reserved_value_mse": reserved["all"]["value_mse"],
            "reserved_policy_kl": reserved["all"]["policy_kl"],
            "teacher_policy_kl": imitation["policy_kl"],
            "teacher_top_move_agreement": imitation["teacher_top_move_agreement"]}
        history.append(row)
        eligible=(getattr(args,'selection','joint')!='policy' or
            imitation['policy_kl']<=history[0]['teacher_policy_kl']+getattr(args,'max_teacher_regression',.05))
        row['teacher_retention_eligible']=eligible
        if score < best_score and eligible:
            best_score,best_step = score,step
            best = (deepcopy(model.state_dict()), deepcopy(sparse.state_dict()) if sparse is not None else None)
        atomic_json(directory/"progress.json", {"phase":"offline_fit", "variant":name, **row,
            "playing_strength_validated":False})
        print(name, json.dumps(row), flush=True)

    evaluate(0)
    for step in range(1,args.updates+1):
        model.train()
        if sparse is not None:
            sparse.train()
        batch = batch_games(train,rng,args.batch_size)
        ce,_,values,logp,_ = policy_loss(model,batch,args.device)
        if sparse is not None:
            values = sparse(tensor_batch([s.observation for s in batch],args.device))
        targets = values.new_tensor([s.value for s in batch])
        if sparse is not None:
            outcome_loss=sparse.outcome_loss(tensor_batch([s.observation for s in batch],args.device),targets)
        else:
            outcome_loss=(values-targets).square().mean()
        loss = (0. if value_only else .1 if name=="teacher_refine" else 1.)*ce+(0. if supervised_only else 1.)*outcome_loss
        if anchored:
            with torch.no_grad():
                _,_,_,ref_logp,_ = policy_loss(reference,batch,args.device)
            ref_p = ref_logp.exp()
            if not value_only:
                loss = loss+(ref_p*(ref_logp-logp)).sum(1).mean()
            teacher_batch = rng.sample(teacher_train,min(args.batch_size,len(teacher_train)))
            teacher_ce,_,_,_,_ = policy_loss(model,teacher_batch,args.device)
            if not value_only:
                loss = loss+(1. if name=="teacher_refine" else .5)*teacher_ce
            if name in ("sparse_mixed","wdl_mixed","value_only_mixed","wdl_value_only","teacher_refine","residual_value_only","teacher_value_only"):
                teacher_values = sparse(tensor_batch([s.observation for s in teacher_batch],args.device))
                loss = loss+(1. if supervised_only else .5)*(teacher_values-teacher_values.new_tensor([s.value for s in teacher_batch])).square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite research loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters,5.,error_if_nonfinite=True)
        optimizer.step()
        if step%args.check_every == 0 or step==args.updates:
            evaluate(step)
    model.load_state_dict(best[0])
    if sparse is not None:
        sparse.load_state_dict(best[1])
    save_checkpoint(directory/"policy.pt",model,metadata={"phase":"offline_rl_ablation", "variant":name,
        "source_initial_sha256": hashlib.sha256((args.run/"initial.pt").read_bytes()).hexdigest(),
        "playing_strength_validated":False})
    if sparse is not None:
        with (directory/"value.pt").open("xb") as f:
            torch.save({"format":"experimental-piece-square-value-v1", "width":sparse.width,
                "configuration":{"grammar_features":sparse.grammar_features,"head":sparse.head,
                    "parameterization":sparse.parameterization,"king_relative":sparse.king_relative,
                    "factorized":sparse.factorized,"normalize_context":sparse.normalize_context},
                "state_dict":sparse.state_dict()},f)
    result = {"variant":name,"best_step":best_step,"optimizer_updates":args.updates,
        "train":metrics(model,train,device=args.device,sparse=sparse),
        "validation":metrics(model,validation,device=args.device,sparse=sparse),
        "teacher_validation":teacher_metrics(model,teacher_validation,device=args.device,sparse=sparse),
        "policy_updates":not value_only,"value_head":sparse.head if sparse is not None else "legacy",
        "rl_outcome_updates":not supervised_only,
        "playing_strength_validated":False, "seconds":perf_counter()-start,
        "scope":("Supervised teacher-value baseline; no RL policy/outcome gradient updates or outcome-based checkpoint selection"
            if supervised_only else "Offline fit on past terminal RL outcomes; teacher supervision explicitly mixed only where named; no new self-play or playing-strength claim")}
    atomic_json(directory/"history.json",history)
    with (directory/"metrics.csv").open("x",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
    atomic_json(directory/"summary.json",result)
    return result,model,sparse


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--corpus",type=Path,required=True)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--updates",type=int,default=256)
    parser.add_argument("--check-every",type=int,default=32)
    parser.add_argument("--batch-size",type=int,default=64)
    parser.add_argument("--learning-rate",type=float,default=1e-4)
    parser.add_argument("--positions-per-game",type=int,default=32)
    parser.add_argument("--seed",type=int,default=2301000000)
    parser.add_argument("--stratified-split",action="store_true")
    parser.add_argument("--ordinary-actor-context",action="store_true")
    parser.add_argument("--selection",choices=['joint','policy'],default='joint',
        help="Policy selection ignores auxiliary value error when a frozen evaluator will be used")
    parser.add_argument('--max-teacher-regression',type=float,default=.05)
    parser.add_argument("--variants",nargs="*",default=["joint_uniform","heads_uniform","anchored_heads","sparse_outcomes","sparse_mixed"])
    args=parser.parse_args(argv)
    if min(args.threads,args.updates,args.check_every,args.batch_size,args.positions_per_game)<1:
        parser.error("counts must be positive")
    if not 0<=args.max_teacher_regression<float('inf'):parser.error('Teacher regression limit must be finite and nonnegative')
    if set(args.variants)-{"joint_uniform","heads_uniform","anchored_heads","sparse_outcomes","sparse_mixed",
            "value_only_mixed","wdl_mixed","wdl_value_only","teacher_refine","residual_value_only","teacher_value_only"}:
        parser.error("Unknown variant")
    if args.selection=='policy' and set(args.variants)-{'joint_uniform','heads_uniform','anchored_heads'}:
        parser.error('Policy-only selection requires joint_uniform, heads_uniform or anchored_heads')
    args.output.mkdir(parents=True,exist_ok=False)
    from chess_app.mcts_training import accumulator_value,training_audit
    atomic_json(args.output/"configuration.json",{
        "arguments":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        "input_sha256":{str(p):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [args.run/"experience.jsonl",args.run/"initial.pt",args.corpus]},
        "source_sha256":{str(p):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__),Path(accumulator_value.__file__),Path(training_audit.__file__)]},
        "selection":('Reserved teacher policy KL + visit KL; auxiliary outcome head not used for policy selection or frozen-NNUE search. Calibration excluded.' if args.selection=='policy' else
            "Reserved outcome MSE + teacher policy KL + visit KL (except teacher_refine). teacher_value_only: reserved teacher objective only. Calibration excluded."),
        "supervision":"Real terminal RL outcomes; recorded MCTS visits; explicitly named offline teacher estimates; no invented cutoff labels",
        "scope":"Adaptive offline development research; fresh matched playing tests required"})
    torch.set_num_threads(args.threads)
    games=load_games(args.run/"experience.jsonl",positions=args.positions_per_game)
    train,validation=split_games([g for g in games if g["record"]["outcome"]=="completed"],stratified=args.stratified_split)
    if not train or not validation:
        raise ValueError("Whole-game train/validation splits must be nonempty")
    teacher_train,teacher_validation,_=load_corpus(args.corpus)
    calibration=[]
    for path in sorted(args.run.glob("value-calibration/check-*/games.jsonl")):
        calibration.extend(load_games(path,positions=args.positions_per_game))
    if args.ordinary_actor_context:
        from chess_app.mcts_training.frozen_rl import canonical_samples
        for game in [*games,*calibration]:
            game['samples']=[(canonical_samples([sample])[0],metadata) for sample,metadata in game['samples']]
        teacher_train,teacher_validation=canonical_samples(teacher_train),canonical_samples(teacher_validation)
    audit={"training":describe(games),"train_split":describe(train),"validation_split":describe(validation),
        "calibration":describe(calibration),"verified_all_saved_labels":True,
        "scope":"All trace histories, turns, policies and labels replayed through authoritative controller; sampled prediction metrics are equal-game means; game-disjoint development split for NEW ablations only: original stopped checkpoints already trained on those games. Not unseen-board or final-test evidence"}
    atomic_json(args.output/"audit.json",audit)
    print("AUDIT",json.dumps(audit),flush=True)
    baselines={}
    for name in ("initial.pt","checkpoint-000016.pt","final.pt"):
        path=args.run/name
        if path.exists():
            model,_=load_checkpoint(path,device=args.device)
            baselines[name]={"train":metrics(model,train,device=args.device),
                "validation":metrics(model,validation,device=args.device),
                "calibration":metrics(model,calibration,device=args.device),
                "teacher_validation":measure(model,teacher_validation,device=args.device)}
            print("BASELINE",name,json.dumps(baselines[name]),flush=True)
    atomic_json(args.output/"baselines.json",baselines)
    results=[]
    for variant in args.variants:
        result,model,sparse=fit_variant(args,variant,train,validation,teacher_train,teacher_validation)
        # Frozen diagnostics only after all selection decisions for this variant.
        result["calibration_diagnostic"]=metrics(model,calibration,device=args.device,sparse=sparse)
        atomic_json(args.output/variant/"summary.json",result)
        results.append(result)
        atomic_json(args.output/"summary.json",{"variants":results,"playing_strength_validated":False})
    return 0


if __name__=="__main__":
    raise SystemExit(main())
