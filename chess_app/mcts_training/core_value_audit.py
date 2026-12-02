"""Raw NNUE calibration on replay-verified Core rollout outcomes, without fitting.

These are outcomes under the recorded policies, not minimax values or a causal
test of NNUE search utility. Cutoffs retain predictions but have no outcome label.
"""
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from chess_app.core import ChessGame
from chess_app.mcts_training.extensive_state import atomic_json
from chess_app.mcts_training.frozen_nnue import FrozenNNUEEvaluator
from chess_app.mcts_training.search import board_score
from chess_app.mcts_training.state import clone_game


def position_rows(record,*,source,game_id,evaluator,positions=12):
    moves=record['moves']
    if not moves:return []
    selected=set(np.linspace(0,len(moves)-1,min(positions,len(moves)),dtype=int).tolist())
    game=clone_game(ChessGame(record['grammar'],record['challenged_color'],record['initial_fen']))
    rows=[]
    for ply,move in enumerate(moves):
        if game.is_over:raise ValueError('Recorded history continues after a terminal')
        if ply in selected:
            legal=tuple(m.uci() for m in game.board.legal_moves)
            compliant=tuple(m.uci() for m in game.compliant_moves())
            raw=evaluator.evaluate_value(game)
            progress=game._monitor.progress
            rows.append({'source':source,'game':game_id,'condition':record['challenge'],
                'grammar':record['grammar'],'ply':ply,'plies_remaining':len(moves)-ply,
                'actor_white':game.board.turn,'challenged_white':game.challenged_color,
                'actor_is_challenged':game.board.turn==game.challenged_color,
                'fen':game.board.fen(),'nnue_value':raw,
                'heuristic_value':float(np.tanh(board_score(game.board,game.board.turn)/8.)),
                'mask_restricted':len(compliant)<len(legal),
                'pending_rm':any(p.pending for p in progress),
                'rm_states':','.join(p.state for p in progress),
                'ordinary':not bool(game.rules),'outcome':record['outcome'],'reason':record['reason'],
                'target':None})
        result=game.submit_move(move)
        if not result.committed:raise ValueError('Recorded action is not compliant')
    completed=record['outcome']=='completed'
    if completed!=game.is_over:raise ValueError('Recorded completion does not match replay')
    if completed:
        if record['winner']!=game.result.winner or record['reason']!=game.result.reason.value:
            raise ValueError('Recorded terminal label does not match controller replay')
        for row in rows:
            row['target']=0. if game.result.winner is None else 1. if game.result.winner==row['actor_white'] else -1.
    for row in rows:
        for name in ('nnue','heuristic','zero'):
            prediction=0. if name=='zero' else row[name+'_value']
            row[name+'_squared_error']=None if row['target'] is None else (prediction-row['target'])**2
    return rows


def metrics(rows):
    labelled=[r for r in rows if r['target'] is not None]
    games=defaultdict(list)
    for row in labelled:games[(row['source'],row['game'])].append(row)
    result={'positions':len(rows),'labelled_positions':len(labelled),'completed_games':len(games),
        'cutoff_games':len({(r['source'],r['game']) for r in rows if r['target'] is None}),
        'target_counts':dict(Counter(str(r['target']) for r in labelled))}
    for name in ('nnue','heuristic','zero'):
        result[name+'_mse']=float(np.mean([np.mean([r[name+'_squared_error'] for r in group]) for group in games.values()])) if games else None
    result['aggregation']='Equal selected positions within each completed game, then equal games; cutoffs excluded from outcome error'
    return result


def report(rows):
    def grouped(key):
        groups=defaultdict(list)
        for row in rows:groups[str(key(row))].append(row)
        return {name:metrics(group) for name,group in sorted(groups.items())}
    return {'overall':metrics(rows),'by_source':grouped(lambda r:r['source']),
        'by_condition':grouped(lambda r:r['condition']),
        'by_rm_context':grouped(lambda r:'ordinary' if r['ordinary'] else 'restricted_action_mask' if r['mask_restricted'] else 'pending_rm' if r['pending_rm'] else 'other_core'),
        'by_actor':grouped(lambda r:'challenged' if r['actor_is_challenged'] else 'opponent'),
        'by_terminal_reason':grouped(lambda r:r['reason']),
        'by_distance_to_terminal':grouped(lambda r:'last_16' if r['plies_remaining']<=16 else 'earlier'),
        'calibration_bins':[{'lower':lower,'upper':lower+.2,**metrics([r for r in rows if lower<=r['nnue_value']<lower+.2]),
            'mean_prediction':float(np.mean([r['nnue_value'] for r in rows if lower<=r['nnue_value']<lower+.2 and r['target'] is not None])) if any(lower<=r['nnue_value']<lower+.2 and r['target'] is not None for r in rows) else None,
            'mean_outcome':float(np.mean([r['target'] for r in rows if lower<=r['nnue_value']<lower+.2 and r['target'] is not None])) if any(lower<=r['nnue_value']<lower+.2 and r['target'] is not None for r in rows) else None}
            for lower in np.linspace(-1,.8,10)],
        'scope':'Observed-policy rollout calibration, not minimax truth, causal search benefit, Elo or an optimized residual'}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experience',type=Path,nargs='+',required=True)
    parser.add_argument('--nnue',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--positions-per-game',type=int,default=12)
    args=parser.parse_args(argv)
    if args.positions_per_game<1:parser.error('positions-per-game must be positive')
    args.output.mkdir(parents=True,exist_ok=False)
    atomic_json(args.output/'configuration.json',{'inputs':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [*args.experience,args.nnue]},
        'positions_per_game':args.positions_per_game,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    evaluator=FrozenNNUEEvaluator(None,args.nnue)
    rows=[]
    with (args.output/'positions.jsonl').open('x') as stream:
        for path in args.experience:
            for game_id,line in enumerate(path.read_text().splitlines()):
                record=json.loads(line)
                batch=position_rows(record,source=path.parent.name,game_id=game_id,evaluator=evaluator,positions=args.positions_per_game)
                for row in batch:stream.write(json.dumps(row)+'\n')
                stream.flush();rows.extend(batch)
                if (game_id+1)%16==0:print('AUDIT',path.parent.name,game_id+1,'games',len(rows),'positions',flush=True)
    summary=report(rows);atomic_json(args.output/'summary.json',summary)
    if rows:
        with (args.output/'positions.csv').open('x',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(summary['overall']),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
