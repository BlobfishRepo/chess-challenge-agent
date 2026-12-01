"""Read-only ordinary-board value diagnostics against a fixed-node teacher.

This creates new reports. Teacher proxy errors do not establish playing strength
or RM value accuracy, and no positions or labels are used for optimization.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import chess
import chess.engine

from chess_app.core import ChessGame
from chess_app.mcts.extensive_state import atomic_json
from chess_app.mcts.frozen_nnue import FrozenNNUEEvaluator,bounded_value
from chess_app.mcts.state import clone_game
from chess_app.mcts.tactical import refine_value


def positions(paths,per_game):
    seen=set();result=[]
    for path in paths:
        for number,line in enumerate(Path(path).read_text().splitlines()):
            record=json.loads(line)
            if record.get('grammar')!='CHALLENGE()':continue
            moves=record['moves']
            if len(moves)<=12:continue
            selected={12+i*(len(moves)-13)//max(1,per_game-1) for i in range(per_game)}
            game=ChessGame('CHALLENGE()',record.get('challenged_color',True),record.get('initial_fen'))
            initial=game.snapshot().initial_fen
            for ply,move in enumerate(moves):
                if game.is_over:raise ValueError('Moves follow an actual terminal in audit input')
                key=(initial,tuple(game._history))
                if ply in selected and key not in seen and not game.board.can_claim_draw():
                    seen.add(key)
                    noisy=game.board.is_check() or any(game.board.is_capture(m) or m.promotion for m in game.board.legal_moves)
                    result.append((f'{Path(path).resolve()}#{number}',ply,
                        'checked' if game.board.is_check() else 'noisy' if noisy else 'quiet',clone_game(game)))
                if not game.submit_move(move).committed:raise ValueError('Illegal move in audit input')
    return result


def summarize(rows):
    groups=defaultdict(lambda:defaultdict(list))
    for row in rows:
        for band in ('all',row['band']):groups[band][row['game']].append(row)
    return {band:{'games':len(games),'positions':sum(len(group) for group in games.values()),
        **{key:sum(sum(row[key] for row in group)/len(group) for group in games.values())/len(games)
           for key in ('static_squared_error','quiescence_squared_error')},
        'completed_q_positions':sum(bool(row['q_completed_depth']) for group in games.values() for row in group)}
        for band,games in groups.items()}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--games',type=Path,nargs='+',required=True)
    for name in ('engine','nnue','output'):p.add_argument('--'+name,type=Path,required=True)
    for name,default in [('positions',128),('positions-per-game',8),('teacher-nodes',20000),
                         ('q-depth',6),('q-nodes',128),('seed',2317000000)]:p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--q-seconds',type=float,default=.02)
    args=p.parse_args(argv)
    if min(args.positions,args.positions_per_game,args.teacher_nodes,args.q_depth,args.q_nodes,args.q_seconds)<=0:p.error('Positive counts and budgets required')
    selected=positions(args.games,args.positions_per_game)
    random.Random(args.seed).shuffle(selected);selected=selected[:args.positions]
    if not selected:p.error('No eligible ordinary positions')
    args.output.mkdir(parents=True,exist_ok=False)
    atomic_json(args.output/'configuration.json',{'arguments':json.loads(json.dumps(vars(args),default=str)),
        'input_sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in [*args.games,args.engine,args.nnue]},
        'tactical_source_sha256':hashlib.sha256(Path(__file__).with_name('tactical.py').read_bytes()).hexdigest(),
        'selection':'Uniform played positions after 12 plies; exact shared histories deduplicated; claimable draws excluded to avoid draw-protocol mismatch',
        'scope':'Adaptive fixed-node teacher board-value proxy; equal games, no optimization, no RM outcome or playing-strength claim'})
    static=FrozenNNUEEvaluator(None,args.nnue);rows=[];started=perf_counter()
    settings={'Threads':1,'Hash':16,'Skill Level':20,'UCI_LimitStrength':False}
    with chess.engine.SimpleEngine.popen_uci(str(args.engine),timeout=30) as teacher, \
            (args.output/'positions.jsonl').open('x') as stream:
        teacher.configure(settings)
        atomic_json(args.output/'teacher.json',{'id':teacher.id,'options':settings,'nodes_per_position':args.teacher_nodes})
        for game_id,ply,band,game in selected:
            value=static.evaluate_value(game)
            q_value,stats=refine_value(game,static,value,depth=args.q_depth,nodes=args.q_nodes,
                seconds=args.q_seconds,mode='quiescence')
            info=teacher.analyse(game.board,chess.engine.Limit(nodes=args.teacher_nodes),game=object())
            cp=info['score'].pov(game.board.turn).score(mate_score=32000)
            target=bounded_value(cp)
            row={'game':game_id,'ply':ply,'band':band,'fen':game.board.fen(),'history':[move.uci() for move in game._history],
                'static_value':value,'quiescence_value':q_value,'teacher_cp':cp,'teacher_value':target,
                'teacher_actual_nodes':info.get('nodes'),'teacher_depth':info.get('depth'),
                'q_nodes':stats['ab_nodes'],'q_completed_depth':stats['ab_completed_depth'],
                'q_fully_quiet':stats['q_fully_quiet'],'static_squared_error':(value-target)**2,
                'quiescence_squared_error':(q_value-target)**2}
            rows.append(row);stream.write(json.dumps(row)+'\n');stream.flush()
            if len(rows)%16==0:
                atomic_json(args.output/'progress.json',{'positions':len(rows),'planned':len(selected),'seconds':perf_counter()-started})
                print('QUIESCENCE AUDIT',len(rows),'/',len(selected),flush=True)
    summary={'by_band':summarize(rows),'seconds':perf_counter()-started,'rl_verified':False,
        'playing_strength_validated':False,'scope':'Equal-game board-value teacher proxy only; no optimization or RM outcome inference'}
    atomic_json(args.output/'summary.json',summary)
    with (args.output/'metrics.csv').open('x',newline='') as stream:
        fields=[key for key in rows[0] if key!='history'];writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader();writer.writerows({key:row[key] for key in fields} for row in rows)
    print(json.dumps(summary),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
