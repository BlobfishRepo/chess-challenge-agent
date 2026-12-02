"""Frozen screening matches for experimental policy/value sidecars, retaining MCTS.

Development screens are not promotion, Elo, or a guarantee of strong chess.
"""
import argparse
from collections import defaultdict, Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch

from chess_app.mcts_training.accumulator_value import AccumulatorValueNet, AccumulatorCache
from chess_app.mcts_training.extensive_state import atomic_json
from chess_app.mcts_training.network import NeuralEvaluator, load_checkpoint, tensor_batch


class SparsePolicyEvaluator:
    def __init__(self, policy, value, weight, policy_mode="all",ordinary_actor_context=False):
        if not 0 <= weight <= 1:
            raise ValueError("value blend must be in [0,1]")
        self.policy=NeuralEvaluator(policy,device="cpu",ordinary_actor_context=ordinary_actor_context)
        if policy_mode not in ("all","root","heuristic"):
            raise ValueError("Unknown policy depth mode")
        self.policy_mode,self.root_ply=policy_mode,None
        from chess_app.mcts_training.search import HeuristicEvaluator
        self.heuristic=HeuristicEvaluator()
        self.value=value.eval() if value is not None else None
        self.cache=AccumulatorCache(self.value) if value is not None else None
        self.weight=weight

    @torch.inference_mode()
    def evaluate(self,game,moves):
        use_neural=self.policy_mode=="all" or (self.policy_mode=="root" and len(game._history)==self.root_ply)
        priors,baseline=(self.policy if use_neural else self.heuristic).evaluate(game,moves)
        if self.value is None:
            return priors,baseline
        observations=tensor_batch([self.policy.observation(game)],"cpu")
        white,black=self.cache.get(game.board)
        value=float(self.value.finish(observations,white[None],black[None])[0])
        return priors,(1-self.weight)*baseline+self.weight*value


def evaluator(policy_path,value_path=None,weight=0.,policy_mode="all",ordinary_actor_context=False):
    model,_=load_checkpoint(Path(policy_path))
    model.value_neural_weight=0.
    if value_path is None:
        return NeuralEvaluator(model,ordinary_actor_context=ordinary_actor_context) if policy_mode=="all" else SparsePolicyEvaluator(model,None,0.,policy_mode,ordinary_actor_context)
    document=torch.load(value_path,map_location="cpu",weights_only=True)
    if document["format"]!="experimental-piece-square-value-v1":
        raise ValueError("Unsupported value checkpoint")
    value=AccumulatorValueNet(width=document["width"],**document.get("configuration",{}))
    value.load_state_dict(document["state_dict"])
    return SparsePolicyEvaluator(model,value,weight,policy_mode,ordinary_actor_context)


from chess_app.mcts_training.search import MCTSAgent


class RootGuidedMCTSAgent(MCTSAgent):
    """Research-only root policy hook; production MCTS behavior is unchanged."""
    def search(self,game,**kwargs):
        if hasattr(self.evaluator,"root_ply"):
            self.evaluator.root_ply=len(game._history)
        before={key:getattr(self.evaluator,key,0) for key in ('tablebase_hits','nnue_prior_evaluations')}
        result=super().search(game,**kwargs)
        for key,value in before.items():
            if hasattr(self.evaluator,key):result.diagnostics[key]=getattr(self.evaluator,key)-value
        return result


def add_tactical_arguments(parser):
    parser.add_argument('--extend-checks',action='store_true')
    parser.add_argument('--ab-mode',choices=['full','quiescence','full-quiescence'],default='full')
    parser.add_argument('--ab-depth',type=int,default=2)
    parser.add_argument('--ab-nodes',type=int,default=256)
    parser.add_argument('--ab-every',type=int,default=16)
    parser.add_argument('--ab-seconds',type=float,default=.05)
    parser.add_argument('--ab-weight',type=float,default=.5)


def search_config(task):
    from chess_app.mcts_training.search import SearchConfig
    return SearchConfig(simulations=task['simulations'],move_seconds=task['move_seconds'],
        extend_checks=task.get('extend_checks',False),
        c_puct=task.get('c_puct',1.5),reuse_tree=task.get('reuse_tree',False),
        solve_tree=task.get('solve_tree',False),minimax_weight=task.get('minimax_weight',0.),
        fpu_parent=task.get('fpu_parent',False),fpu_reduction=task.get('fpu_reduction',.2),
        ab_depth=task.get('ab_depth',2) if task['variant']=='hybrid' else 0,
        ab_mode=task.get('ab_mode','full'),
        ab_nodes=task.get('ab_nodes',256),ab_every=task.get('ab_every',16),
        ab_seconds=task.get('ab_seconds',.05),ab_weight=task.get('ab_weight',.5))


def play(task,deadline):
    from chess_app.mcts_training import parallel_games
    from chess_app.mcts_training.ladder import OPENINGS
    from chess_app.mcts_training.search import MCTSAgent,SearchConfig
    from chess_app.mcts_training.validation import evaluate_matches
    from chess_app.rl.challenges import ChallengeSpec
    context=task.get("ordinary_actor_context",False)
    candidate=evaluator(task["policy"],task["value"],task["weight"],task.get("policy_mode","all"),context)
    parent=evaluator(task["parent"],policy_mode=task.get("parent_policy_mode","all"),ordinary_actor_context=context) if task["opponent"]=="parent" else None
    if task.get("nnue") or task.get("parent_nnue"):
        from chess_app.mcts_training.frozen_nnue import FrozenNNUEEvaluator,prior_options
        if task.get("nnue"):
            candidate=FrozenNNUEEvaluator(candidate,task["nnue"],task.get("nnue_scale",400.),**prior_options(task))
        if parent is not None and task.get("parent_nnue"):
            parent=FrozenNNUEEvaluator(parent,task["parent_nnue"],task.get("nnue_scale",400.),**prior_options(task,parent=True))
    if task.get('rm_residual'):
        from chess_app.mcts_training.rm_residual import RMResidualEvaluator,restore
        blob=Path(task['rm_residual']).read_bytes()
        document=torch.load(task['policy'],map_location='cpu',weights_only=True)
        expected=document.get('metadata',{}).get('rm_residual_sha256')
        if expected and hashlib.sha256(blob).hexdigest()!=expected:raise ValueError('Policy/RM residual checkpoint mismatch')
        candidate=RMResidualEvaluator(candidate,restore(blob))
    if task.get("tablebase") or task.get("parent_tablebase"):
        from chess_app.mcts_training.syzygy_support import EndgameEvaluator
        if task.get("tablebase"):candidate=EndgameEvaluator(candidate,task["tablebase"])
        if parent is not None and task.get("parent_tablebase"):parent=EndgameEvaluator(parent,task["parent_tablebase"])
    config=search_config(task)
    # Parent has the same backend; heuristic opponent remains plain MCTS.
    other=config if parent else SearchConfig(simulations=task["simulations"],move_seconds=task["move_seconds"],
        extend_checks=task.get('extend_checks',False),
        c_puct=task.get("c_puct",1.5),reuse_tree=task.get("reuse_tree",False),
        solve_tree=task.get("solve_tree",False),minimax_weight=task.get("minimax_weight",0.),
        fpu_parent=task.get("fpu_parent",False),fpu_reduction=task.get("fpu_reduction",.2))
    def stopped():
        stop=parallel_games._worker_stop
        return perf_counter()>=deadline or (stop is not None and stop.is_set())
    openings=([OPENINGS[task["pair"]%len(OPENINGS)][1].split()]
              if task["grammar"]=="CHALLENGE()" else None)
    with ExitStack() as stack:
        opponent_factory=lambda seed:RootGuidedMCTSAgent(other,parent,seed=seed)
        engine_protocol=None
        if task['opponent']=='stockfish':
            if task['grammar']!='CHALLENGE()':raise ValueError('Stockfish screen requires ordinary chess')
            import chess.engine
            from chess_app.mcts_training.ladder import StockfishPlayer
            engine=stack.enter_context(chess.engine.SimpleEngine.popen_uci(task['stockfish'],timeout=30))
            settings={'Threads':1,'Hash':16,'Skill Level':20,'UCI_LimitStrength':False}
            engine.configure(settings)
            engine_protocol={'id':engine.id,'options':settings,'nodes_per_move':task['stockfish_nodes'],
                'scope':'Fixed-node ordinary opponent; different search from MCTS; no human Elo or full-budget Stockfish equivalence'}
            opponent_factory=lambda seed:StockfishPlayer(engine,task['stockfish_nodes'])
        result=evaluate_matches(lambda seed:RootGuidedMCTSAgent(config,candidate,seed=task["seed"] if task.get("symmetric_seeds") else seed),
            (ChallengeSpec(task["challenge"],task["grammar"]),),
            opponent_factory=opponent_factory,
            opponent=task["opponent"],games=2,seed=task["seed"],
            max_plies=task["max_plies"],max_seconds=task["game_seconds"],
            stop_requested=stopped,verbose=False,opening_sequences=openings)
        if engine_protocol:
            for row in result['episodes']:row['stockfish_protocol']=engine_protocol
    if task.get("symmetric_seeds"):
        for row in result["episodes"]:
            row.update(candidate_seed=task["seed"],opponent_seed=task["seed"],
                seed_mode="same search seed within color pair")
    return result


def summarize(records,pairs):
    from chess_app.mcts_training.strength_confirmation import interval
    groups=defaultdict(list)
    for row in records:
        groups[(row["candidate"],row["challenge"],row["opponent"])].append(row)
    result=[]
    for (candidate,challenge,opponent),rows in groups.items():
        by_pair=defaultdict(list)
        for row in rows:
            if row["outcome"]!="truncated":
                by_pair[row["pair"]].append(1. if row["outcome"]=="win" else .5 if row["outcome"]=="draw" else 0.)
        complete=[sum(values)/2 for values in by_pair.values() if len(values)==2]
        counts=Counter(row["outcome"] for row in rows)
        points=counts['win']+.5*counts['draw']
        unresolved=2*pairs-sum(counts[key] for key in ('win','draw','loss'))
        cell={"candidate":candidate,"challenge":challenge,"opponent":opponent,
            "games":len(rows),"outcomes":dict(counts),"pair_interval":interval(complete),
            'planned_games':2*pairs,'attempt_score_lower':points/(2*pairs),
            'attempt_score_upper':(points+unresolved)/(2*pairs),
            "adequate":len(complete)==pairs and counts["truncated"]==0,
            "agent_errors":sum(row["agent_error"] is not None for row in rows)}
        completed=[row for row in rows if row['outcome'] in ('win','loss','draw')]
        observed=[row for row in completed if row.get('rm_rules_satisfied') is not None]
        if observed:
            satisfied=sum(bool(row['rm_rules_satisfied']) for row in observed)
            cell.update(rm_labelled_completed_games=len(observed),rm_rules_satisfied_completed=satisfied,
                rm_rule_satisfaction_rate=satisfied/len(observed),
                rm_failures_completed=sum(bool(row.get('rm_failed')) for row in observed),
                challenge_win_rate_lower=counts['win']/(2*pairs),
                challenge_win_rate_upper=(counts['win']+unresolved)/(2*pairs),
                rm_metric_scope='Rule satisfaction separate from winning; rate conditions on completed games. Wins are not a forced-win conversion estimate.')
        result.append(cell)
    return result


def main(argv=None):
    from chess_app.mcts_training.datasets import load_datasets,split_specs
    from chess_app.mcts_training.full_game import pgn_text
    from chess_app.mcts_training.learning_protocol import scoped_dataset
    from chess_app.mcts_training.parallel_games import GameCollector
    from chess_app.mcts_training.run_budget import RunBudget
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--experiment",type=Path,required=True)
    parser.add_argument("--nnue",type=Path)
    parser.add_argument('--rm-residual-directory',type=Path,help='Matched rm-initial.pt / rm-final.pt sidecars for foundation/stopped candidates')
    parser.add_argument("--parent-nnue",type=Path)
    parser.add_argument("--stockfish",type=Path,help="Separate ordinary-chess opponent executable; never the search-disabled NNUE helper")
    parser.add_argument("--stockfish-nodes",type=int,default=1000)
    parser.add_argument("--tablebase",type=Path)
    parser.add_argument("--parent-tablebase",type=Path)
    parser.add_argument("--nnue-scale",type=float,default=400.)
    parser.add_argument("--c-puct",type=float,default=1.5)
    parser.add_argument("--reuse-tree",action="store_true")
    parser.add_argument("--solve-tree",action="store_true")
    parser.add_argument("--minimax-weight",type=float,default=0.)
    parser.add_argument("--fpu-parent",action="store_true")
    parser.add_argument("--fpu-reduction",type=float,default=.2)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--candidates",nargs="+",default=["foundation","anchored_heads","sparse_mixed"])
    parser.add_argument("--opponents",nargs="+",default=["parent","heuristic"])
    parser.add_argument("--scope",choices=["standard","core-small","core"],default="standard")
    parser.add_argument("--variant",choices=["mcts","hybrid"],default="mcts")
    parser.add_argument("--pairs",type=int,default=8)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--simulations",type=int,default=4096)
    parser.add_argument("--move-seconds",type=float,default=.1)
    parser.add_argument("--game-seconds",type=float,default=180.)
    parser.add_argument("--seconds",type=float,default=3600.)
    parser.add_argument("--max-plies",type=int,default=1024)
    parser.add_argument("--weight",type=float,default=.25)
    parser.add_argument("--parent-policy-mode",choices=["all","root","heuristic"],default="all")
    parser.add_argument("--ordinary-actor-context",action="store_true")
    parser.add_argument("--symmetric-seeds",action="store_true")
    parser.add_argument("--seed",type=int,default=2302000000)
    add_tactical_arguments(parser)
    from chess_app.mcts_training.frozen_nnue import add_prior_arguments,prior_options
    add_prior_arguments(parser,parent=True)
    parser.add_argument('--nnue-prior-weights',type=float,nargs='+',
        help='Optional matched root-prior ablation grid with a fixed policy checkpoint')
    parser.add_argument('--ab-modes',choices=['full','quiescence','full-quiescence'],nargs='+',
        help='Optional matched tactical-mode grid; all other tactical limits stay fixed')
    args=parser.parse_args(argv)
    search_config(vars(args))
    prior_options(vars(args));prior_options(vars(args),parent=True)
    if args.nnue_prior_weights is not None:
        if args.nnue is None:parser.error('NNUE prior grid requires --nnue')
        for proposed in args.nnue_prior_weights:
            prior_options({'nnue_prior_weight':proposed,'nnue_prior_temperature':args.nnue_prior_temperature})
    if args.ab_modes is not None and args.variant!='hybrid':parser.error('Tactical mode grid requires --variant hybrid')
    if args.rm_residual_directory is not None and args.nnue is None:parser.error('RM residual requires frozen NNUE')
    if set(args.opponents)-{"parent","heuristic","stockfish"} or not 0<=args.weight<=1:
        parser.error("Invalid opponent or blend")
    if 'stockfish' in args.opponents and (args.scope!='standard' or args.stockfish is None or not args.stockfish.is_file()):
        parser.error('Stockfish requires scope standard and an existing --stockfish executable')
    if min(args.pairs,args.workers,args.simulations,args.max_plies,args.game_seconds,args.seconds,args.stockfish_nodes)<=0 or args.move_seconds<0:
        parser.error("Counts and budgets must be positive")
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    document,_=scoped_dataset(load_datasets(["Core"]),args.scope,audit=True)
    specs=split_specs(document,"validation")
    candidates=[]
    hashes={}
    for path in (args.nnue,args.parent_nnue,args.stockfish):
        if path:hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    for directory in (args.tablebase,args.parent_tablebase):
        if directory:
            path=directory/'manifest.json';hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    for name in args.candidates:
        specification,_,policy_mode=name.partition("~")
        policy_mode=policy_mode or "all"
        if policy_mode not in ("all","root","heuristic"):
            parser.error("Candidate policy mode must be all/root/heuristic")
        combination,_,blend=specification.partition("@")
        policy_name,_,value_name=combination.partition("+")
        residual_path=None
        if args.rm_residual_directory is not None:
            if policy_name not in ('foundation','stopped') or value_name:parser.error('RM sidecars require foundation/stopped without another value sidecar')
            residual_path=args.rm_residual_directory/('rm-initial.pt' if policy_name=='foundation' else 'rm-final.pt')
            hashes[str(residual_path)]=hashlib.sha256(residual_path.read_bytes()).hexdigest()
        weight=float(blend) if blend else args.weight
        if not 0<=weight<=1:
            parser.error("Candidate blend must be in [0,1]")
        policy=args.run/("initial.pt" if policy_name=="foundation" else "final.pt") if policy_name in ("foundation","stopped") else args.experiment/policy_name/"policy.pt"
        proposed=args.experiment/(value_name or policy_name)/"value.pt"
        value=proposed if proposed.is_file() else None
        if value_name and value is None:
            raise FileNotFoundError(proposed)
        for path in [policy,*([value] if value is not None else [])]:
            hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        for nnue_weight in args.nnue_prior_weights if args.nnue_prior_weights is not None else [args.nnue_prior_weight]:
            label=f'{name} [NNUE prior {nnue_weight:g}]' if args.nnue_prior_weights is not None else name
            for ab_mode in args.ab_modes if args.ab_modes is not None else [args.ab_mode]:
                mode_label=f'{label} [AB mode {ab_mode}]' if args.ab_modes is not None else label
                candidates.append((mode_label,str(policy),str(value) if value else None,weight,policy_mode,nnue_weight,ab_mode,str(residual_path) if residual_path else None))
    atomic_json(args.output/"configuration.json",{"arguments":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        'source_sha256':{name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('research_matches.py','rm_residual.py','search.py','tactical.py','frozen_nnue.py','syzygy_support.py',
                         'network.py','validation.py','state.py','knowledge.py','ladder.py')},
        'conditions':[{'name':spec.name,'grammar':spec.text} for spec in specs],
        "checkpoint_hashes":hashes,"scope":"Frozen adaptive development screen; not promotion, Elo or final Core test"})
    records=[]
    summary={"completed_tasks":0,"planned_tasks":0,"cells":[],
        "playing_strength_validated":False,"scope":"No completed research screen yet"}
    with RunBudget(args.seconds) as budget,GameCollector(args.workers) as collector, \
            (args.output/"games.jsonl").open("x") as stream,(args.output/"games.pgn").open("x") as pgn:
        tasks=[]
        for pair in range(args.pairs):
            for spec_index,spec in enumerate(specs):
                for name,policy,value,weight,policy_mode,nnue_weight,ab_mode,residual_path in candidates:
                    for opponent in args.opponents:
                        tasks.append(({"policy":policy,"value":value,"weight":weight,
                            "parent":str(args.run/"initial.pt"),"opponent":opponent,"candidate":name,
                            "policy_mode":policy_mode,"parent_policy_mode":args.parent_policy_mode,
                            'rm_residual':residual_path,
                            "ordinary_actor_context":args.ordinary_actor_context,"symmetric_seeds":args.symmetric_seeds,
                            "nnue":str(args.nnue) if args.nnue else None,"parent_nnue":str(args.parent_nnue) if args.parent_nnue else None,
                            "stockfish":str(args.stockfish) if args.stockfish else None,"stockfish_nodes":args.stockfish_nodes,
                            'nnue_prior_weight':nnue_weight,'parent_nnue_prior_weight':args.parent_nnue_prior_weight,
                            'nnue_prior_temperature':args.nnue_prior_temperature,
                            "tablebase":str(args.tablebase) if args.tablebase else None,"parent_tablebase":str(args.parent_tablebase) if args.parent_tablebase else None,
                            "nnue_scale":args.nnue_scale,"c_puct":args.c_puct,"reuse_tree":args.reuse_tree,
                            "solve_tree":args.solve_tree,"minimax_weight":args.minimax_weight,
                            'extend_checks':args.extend_checks,
                            "fpu_parent":args.fpu_parent,"fpu_reduction":args.fpu_reduction,
                            **{key:getattr(args,key) for key in ('ab_depth','ab_nodes','ab_every','ab_seconds','ab_weight')},'ab_mode':ab_mode,
                            "challenge":spec.name,"grammar":spec.text,"pair":pair,"variant":args.variant,
                            "seed":args.seed+spec_index*10000+pair*2,"simulations":args.simulations,
                            "move_seconds":args.move_seconds,"max_plies":args.max_plies,
                            "game_seconds":args.game_seconds},budget.deadline))
        summary['planned_tasks']=len(tasks)
        atomic_json(args.output/'progress.json',summary)
        finished=0
        for index,result in collector.run_tasks(play,tasks,budget=budget,label="Research screening pairs",ordered=False):
            finished+=1
            task=tasks[index][0]
            for row in result["episodes"]:
                row.update(candidate=task["candidate"],opponent=task["opponent"],pair=task["pair"],
                    grammar=task["grammar"],challenged_color=row["color"]=="white")
                row["winner"]=None if row["outcome"] in ("draw","truncated") else row["challenged_color"] if row["outcome"]=="win" else not row["challenged_color"]
                if row["agent_error"]:
                    raise RuntimeError("Experimental agent returned invalid move: "+row["agent_error"])
                records.append(row)
                stream.write(json.dumps(row)+"\n")
                pgn.write(pgn_text(row,event="Frozen research screen"))
            stream.flush();pgn.flush()
            summary={"completed_tasks":finished,"planned_tasks":len(tasks),"cells":summarize(records,args.pairs),
                "playing_strength_validated":False,"scope":"Adaptive screen; pair intervals uncorrected; no strong-chess claim"}
            atomic_json(args.output/"progress.json",summary)
            print("SCREEN",finished,"/",len(tasks),task["candidate"],task["opponent"],
                [r["outcome"] for r in result["episodes"]],flush=True)
        atomic_json(args.output/"summary.json",summary)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
