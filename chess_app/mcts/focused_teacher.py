"""Stronger, focused ordinary-chess labels on preserved TRAINING trajectories.

The saved calibration/development/test trajectories are never ingested. These
are supervised engine estimates, not terminal RL rewards or a strength claim.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter

import chess.engine

from chess_app.core import ChessGame
from chess_app.mcts.engine_teacher import engine_targets,board_group
from chess_app.mcts.extensive_state import atomic_json
from chess_app.mcts.pretrain import load_corpus,save_corpus
from chess_app.mcts.run_budget import RunBudget
from chess_app.mcts.training_audit import load_games,split_games


def generate(args):
    if args.output.exists():
        raise FileExistsError("Focused teacher output must be new")
    train,validation,metadata=load_corpus(args.corpus)
    manifest=json.loads(args.manifest.read_text())
    original=manifest["positions_index"]
    if len(original)!=len(train)+len(validation):
        raise ValueError("Teacher corpus/manifest lengths disagree")
    streams={"train":iter(train),"validation":iter(validation)}
    samples,splits,index,assignments=[],[],[],{}
    for row in original:
        sample=next(streams[row["split"]])
        key=row["board_group"]
        if key in assignments and assignments[key]!=row["split"]:
            raise ValueError("Original teacher boards cross splits")
        assignments[key]=row["split"]
        samples.append(sample);splits.append(row["split"]);index.append(row)
    games=load_games(args.experience,positions=args.positions_per_game)
    _,reserved=split_games([g for g in games if g["record"]["outcome"]=="completed"],stratified=True)
    reserved_ids={game["id"] for game in reserved}
    args.output.mkdir(parents=True)
    start=perf_counter()
    added=excluded_rules=excluded_boards=0
    with RunBudget(args.seconds) as budget,chess.engine.SimpleEngine.popen_uci(str(args.engine.resolve())) as engine:
        engine.configure({"Threads":args.threads,"Hash":128,"UCI_ShowWDL":True})
        identity=dict(engine.id)
        for item in games:
            if budget.training_done or added>=args.positions:
                break
            record=item["record"]
            game=ChessGame(record["grammar"],record["challenged_color"],record["initial_fen"])
            if game.rules:
                excluded_rules+=1;continue
            selected={m["ply"] for _,m in item["samples"]}
            split="validation" if item["id"] in reserved_ids else "train"
            token=object()
            for ply,uci in enumerate(record["moves"]):
                if budget.training_done or added>=args.positions:
                    break
                if ply in selected:
                    key=board_group(game.board)
                    if key in assignments:
                        excluded_boards+=1
                    else:
                        sample,report=engine_targets(game,engine,nodes=args.nodes,
                            seconds=min(args.position_seconds,budget.remaining(args.position_seconds)),
                            top_k=args.top_k,temperature_cp=args.temperature_cp,episode=token)
                        samples.append(sample);splits.append(split);assignments[key]=split
                        index.append({"episode":"focused-"+item["id"],"split":split,
                            "kind":"focused_teacher_position","source":"stockfish_focused_training_trajectory",
                            "board_group":key,"initial_fen":record["initial_fen"],
                            "history":record["moves"][:ply],"grammar":record["grammar"],
                            "challenged_color":record["challenged_color"],
                            "teacher_value_estimate":sample.value,**report})
                        added+=1
                        if added%32==0:
                            progress={"phase":"focused_teacher_generation","positions":added,
                                "requested":args.positions,"seconds":perf_counter()-start,
                                "rl_verified":False,"playing_strength_validated":False}
                            atomic_json(args.output/"progress.json",progress)
                            print("FOCUSED TEACHER",json.dumps(progress),flush=True)
                result=game.submit_move(uci)
                if not result.committed:
                    raise ValueError("Training trajectory contains illegal move")
    if added<args.minimum_positions:
        raise RuntimeError("Insufficient new focused teacher labels; partial evidence preserved")
    report={"format":"knowledge-teacher-corpus-v1","suite_sha256":metadata.get("suite_sha256"),
        "positions":len(samples),"new_engine_positions":added,"split_counts":dict(Counter(splits)),
        "source_counts":dict(Counter(row["source"] for row in index)),
        "engine":identity,"engine_sha256":hashlib.sha256(args.engine.read_bytes()).hexdigest(),
        "arguments":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        "input_sha256":{str(p):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [args.experience,args.corpus,args.manifest]},
        "excluded_rule_games":excluded_rules,"duplicate_or_preassigned_boards":excluded_boards,
        "value_target":"Supervised engine WDL expectation, not terminal game outcome",
        "split":"Original teacher assignments preserved; new trajectories reserved as whole games with board deduplication",
        "seconds":perf_counter()-start,"rl_verified":False,"playing_strength_validated":False}
    save_corpus(args.output/"teacher.npz",samples,splits,report)
    atomic_json(args.output/"teacher-manifest.json",{**report,"positions_index":index})
    atomic_json(args.output/"summary.json",report)
    atomic_json(args.output/"progress.json",{"phase":"stopped",**report})
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experience",type=Path,required=True)
    parser.add_argument("--corpus",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--engine",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--positions",type=int,default=2048)
    parser.add_argument("--minimum-positions",type=int,default=256)
    parser.add_argument("--positions-per-game",type=int,default=16)
    parser.add_argument("--nodes",type=int,default=400000)
    parser.add_argument("--top-k",type=int,default=4)
    parser.add_argument("--temperature-cp",type=float,default=80.)
    parser.add_argument("--position-seconds",type=float,default=1.)
    parser.add_argument("--seconds",type=float,default=5400.)
    parser.add_argument("--threads",type=int,default=2)
    args=parser.parse_args(argv)
    if min(args.positions,args.minimum_positions,args.positions_per_game,args.nodes,args.top_k,
           args.temperature_cp,args.position_seconds,args.seconds,args.threads)<=0:
        parser.error("Counts and budgets must be positive")
    if args.minimum_positions>args.positions:
        parser.error("Minimum positions exceeds request")
    print(json.dumps(generate(args)),flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
