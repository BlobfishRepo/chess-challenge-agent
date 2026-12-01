"""Can a frozen MCTS agent convert teacher-reported won ordinary positions?

These are reserved development study positions, not a general strength/Elo
test. FEN clocks/history reset for the stated conversion task; custom rules are
never used. A draw is a failed conversion, not half a successful conversion.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter

import chess
import torch

from chess_app.mcts.extensive_state import atomic_json


def cases(manifest,count,seed):
    from chess_app.mcts.engine_teacher import board_group
    from chess_app.mcts.value_distillation import restored_board
    document=json.loads(Path(manifest).read_text())
    found={}
    for row in document["positions_index"]:
        if row["split"]!="validation" or not row.get("scores_cp") or row["grammar"]!="CHALLENGE()":
            continue
        best=max(row["scores_cp"].values())
        distance=32000-best
        if not 3<=distance<=30:
            continue
        board=restored_board(row)
        if len(board.piece_map())>4 or any(p.color!=board.turn and p.piece_type!=chess.KING for p in board.piece_map().values()):
            continue
        if not (board.pieces(chess.QUEEN,board.turn) or board.pieces(chess.ROOK,board.turn)):
            continue
        board.halfmove_clock=0;board.fullmove_number=1
        key=min(board_group(board),board_group(board.mirror()))
        found.setdefault(key,{"fen":board.fen(),"reported_mate_moves":distance})
    ordered=sorted(found,key=lambda key:hashlib.sha256((str(seed)+key).encode()).hexdigest())
    if len(ordered)<count:
        raise ValueError(f"Only {len(ordered)} eligible reserved conversion cases; requested {count}")
    return [{"name":f"conversion-{i:04d}",**found[key]} for i,key in enumerate(ordered[:count])]


def play(task,deadline):
    from chess_app.core import ChessGame
    from chess_app.mcts import parallel_games
    from chess_app.mcts.research_matches import evaluator,RootGuidedMCTSAgent,search_config
    from chess_app.mcts.search import MCTSAgent,SearchConfig
    records=[]
    for mirrored in (False,True):
        board=chess.Board(task["case"]["fen"])
        if mirrored:board=board.mirror()
        color=board.turn
        game=ChessGame("CHALLENGE()",color,board.fen())
        value=evaluator(task["policy"],task["value"],task["weight"],task["policy_mode"],True)
        if task.get("nnue"):
            from chess_app.mcts.frozen_nnue import FrozenNNUEEvaluator,prior_options
            value=FrozenNNUEEvaluator(value,task["nnue"],task.get("nnue_scale",400.),**prior_options(task))
        if task.get("tablebase"):
            from chess_app.mcts.syzygy_support import EndgameEvaluator
            value=EndgameEvaluator(value,task["tablebase"])
        config=search_config(task)
        agent=RootGuidedMCTSAgent(config,value,seed=task["seed"])
        defender=MCTSAgent(SearchConfig(simulations=task["simulations"],move_seconds=task["move_seconds"]),seed=task["seed"])
        started=perf_counter();cutoff="ply_limit";moves=[];tablebase_hits=0
        for _ in range(task["max_plies"]):
            stop=parallel_games._worker_stop
            if perf_counter()>=deadline or (stop is not None and stop.is_set()):
                cutoff="run_stop_requested";break
            if perf_counter()-started>=task["game_seconds"]:
                cutoff="game_time_limit";break
            player=agent if game.board.turn==color else defender
            search=player.search(game)
            tablebase_hits+=search.diagnostics.get('tablebase_hits',0)
            move=search.move
            result=game.submit_move(move)
            if not result.committed:raise RuntimeError("Invalid move in conversion probe")
            moves.append(move)
            if game.is_over:break
        winner=game.result.winner if game.is_over else None
        outcome=("truncated" if not game.is_over else "draw" if winner is None else "win" if winner==color else "loss")
        records.append({"challenge":task["case"]["name"],"grammar":"CHALLENGE()",
            "initial_fen":chess.Board(task["case"]["fen"]).mirror().fen() if mirrored else task["case"]["fen"],
            "challenged_color":color,"winner":winner,"outcome":outcome,
            "reason":game.result.reason.value if game.is_over else cutoff,"moves":moves,
            "seed":task["seed"],"mirrored":mirrored,"seconds":perf_counter()-started,
            "tablebase_hits":tablebase_hits,
            "reported_mate_moves":task["case"]["reported_mate_moves"]})
    return records


def summarize(records,planned):
    from chess_app.mcts.strength_confirmation import interval
    counts=Counter(row["outcome"] for row in records)
    by_case={}
    for row in records:
        if row["outcome"]!="truncated":
            by_case.setdefault(row["challenge"],[]).append(float(row["outcome"]=="win"))
    paired=[sum(rows)/2 for rows in by_case.values() if len(rows)==2]
    completed=len(records)-counts["truncated"]
    return {"planned_games":planned,"games":len(records),"outcomes":dict(counts),
        "conversion_rate_completed":counts["win"]/completed if completed else None,
        "pair_interval":interval(paired),"adequate":len(paired)*2==planned,
        "external_endgame_hits":sum(row.get('tablebase_hits',0) for row in records),
        "playing_strength_validated":False,
        "scope":"Reserved teacher-reported winning endgame study positions; reset clocks/history; draws fail conversion; cutoffs unresolved. Not general strength or Elo."}


def main(argv=None):
    from chess_app.mcts.full_game import pgn_text
    from chess_app.mcts.parallel_games import GameCollector
    from chess_app.mcts.run_budget import RunBudget
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--policy",type=Path,required=True)
    parser.add_argument("--value",type=Path)
    parser.add_argument("--nnue",type=Path)
    parser.add_argument("--tablebase",type=Path)
    parser.add_argument("--nnue-scale",type=float,default=400.)
    parser.add_argument("--c-puct",type=float,default=1.5)
    parser.add_argument("--reuse-tree",action="store_true")
    parser.add_argument("--solve-tree",action="store_true")
    parser.add_argument("--minimax-weight",type=float,default=0.)
    parser.add_argument("--fpu-parent",action="store_true")
    parser.add_argument("--fpu-reduction",type=float,default=.2)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--label",default="candidate")
    parser.add_argument("--variant",choices=["mcts","hybrid"],default="mcts")
    parser.add_argument("--policy-mode",choices=["all","root","heuristic"],default="root")
    parser.add_argument("--weight",type=float,default=1.)
    parser.add_argument("--cases",type=int,default=20)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--simulations",type=int,default=64)
    parser.add_argument("--move-seconds",type=float,default=0.)
    parser.add_argument("--game-seconds",type=float,default=180.)
    parser.add_argument("--max-plies",type=int,default=256)
    parser.add_argument("--seconds",type=float,default=3600.)
    parser.add_argument("--seed",type=int,default=2307000000)
    from chess_app.mcts.research_matches import add_tactical_arguments,search_config
    add_tactical_arguments(parser)
    from chess_app.mcts.frozen_nnue import add_prior_arguments,prior_options
    add_prior_arguments(parser)
    args=parser.parse_args(argv)
    prior_options(vars(args))
    search_config(vars(args))
    if min(args.cases,args.workers,args.simulations,args.game_seconds,args.max_plies,args.seconds)<=0 or args.move_seconds<0 or not 0<=args.weight<=1:
        parser.error("Invalid counts or budgets")
    selected=cases(args.manifest,args.cases,args.seed)
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    atomic_json(args.output/"configuration.json",{"arguments":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        "input_sha256":{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.manifest,args.policy,*([args.value] if args.value else []),*([args.nnue] if args.nnue else []),*([args.tablebase/'manifest.json'] if args.tablebase else [])]},
        "source_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name("search.py"),Path(__file__).with_name("frozen_nnue.py")]},
        "cases":selected,"ordinary_actor_context":True,"scope":__doc__})
    records=[]
    atomic_json(args.output/"progress.json",{"label":args.label,**summarize(records,len(selected)*2)})
    with RunBudget(args.seconds) as budget,GameCollector(args.workers) as collector, \
            (args.output/"games.jsonl").open("x") as stream,(args.output/"games.pgn").open("x") as pgn:
        tasks=[({"case":case,"policy":str(args.policy),"value":str(args.value) if args.value else None,
            "weight":args.weight,"policy_mode":args.policy_mode,"variant":args.variant,
            "nnue":str(args.nnue) if args.nnue else None,"nnue_scale":args.nnue_scale,
            "tablebase":str(args.tablebase) if args.tablebase else None,
            'nnue_prior_weight':args.nnue_prior_weight,'nnue_prior_temperature':args.nnue_prior_temperature,
            "c_puct":args.c_puct,"reuse_tree":args.reuse_tree,
            "solve_tree":args.solve_tree,"minimax_weight":args.minimax_weight,
            'extend_checks':args.extend_checks,
            "fpu_parent":args.fpu_parent,"fpu_reduction":args.fpu_reduction,
            **{key:getattr(args,key) for key in ('ab_mode','ab_depth','ab_nodes','ab_every','ab_seconds','ab_weight')},
            "simulations":args.simulations,"move_seconds":args.move_seconds,
            "game_seconds":args.game_seconds,"max_plies":args.max_plies,
            "seed":args.seed+i*2},budget.deadline) for i,case in enumerate(selected)]
        finished=0
        for index,rows in collector.run_tasks(play,tasks,budget=budget,label="Winning conversion pairs",ordered=False):
            finished+=1
            for row in rows:
                records.append(row);stream.write(json.dumps(row)+"\n")
                pgn.write(pgn_text(row,event="Reserved winning conversion probe"))
            stream.flush();pgn.flush()
            report={"label":args.label,**summarize(records,len(selected)*2)}
            atomic_json(args.output/"progress.json",report)
            print("CONVERSION",finished,"/",len(selected),report["outcomes"],flush=True)
        report={"label":args.label,**summarize(records,len(selected)*2)}
        atomic_json(args.output/"summary.json",report)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
