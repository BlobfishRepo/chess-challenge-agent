"""Full-Core self-play policy iteration with frozen NNUE; no pilot gates.

The v7 supervised policy is the starting point. MCTS visit targets train the
policy, with teacher replay and an initial-policy anchor. The legacy value head
and terminal actor stay off. An optional independent zero-start RM residual
learns constrained values. Strength is measured separately.
"""
import argparse
import json
from pathlib import Path


def training_arguments(args):
    """One explicit recipe shared by the CLI, Slurm launcher and tests."""
    result=[]
    for key in ('policy','corpus','nnue','output','device','seconds','rounds','workers','seed'):
        result.extend(('--'+key,str(getattr(args,key))))
    result.extend([
        '--scope','core','--variant','mcts','--policy-mode','root',
        '--trainable','policy','--outcome-weight','0','--policy-outcome-weight','0',
        '--neural-exploration','0','--reuse-tree','--solve-tree','--minimax-weight','0.25',
        '--simulations','256','--move-seconds','0','--nnue-scale','400',
        '--games-per-round','8','--updates-per-round','32','--batch-size','128',
        '--replay-games','512','--ordinary-fraction',str(1/3),
        '--max-plies','1024','--game-seconds','900','--exploration-plies','12',
        '--learning-rate','0.00002','--teacher-weight','1','--anchor-weight','0.25',
        '--nnue-prior-weight','0','--no-teacher-stop','--checkpoint-every','25',
        '--save-latest','--threads','2',
    ])
    if args.tablebase is not None:result.extend(('--tablebase',str(args.tablebase)))
    if getattr(args,'rm_residual',False):result.append('--rm-residual')
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('policy','corpus','nnue','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--tablebase',type=Path)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--seconds',type=float,default=259200)
    parser.add_argument('--rounds',type=int,default=100000)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--seed',type=int,default=2361200000)
    parser.add_argument('--plan-only',action='store_true')
    parser.add_argument('--rm-residual',action='store_true',help='Train a zero-start RM value correction with legal-prefix counterfactual replay')
    args=parser.parse_args(argv)
    if not 1<=args.workers<=8:parser.error('workers must be between 1 and 8')
    for key in ('policy','corpus','nnue'):
        if not getattr(args,key).is_file():parser.error(f'{key} file is missing: {getattr(args,key)}')
    if args.tablebase is not None and not (args.tablebase/'manifest.json').is_file():
        parser.error('tablebase directory requires its verified manifest.json')
    if args.output.exists():parser.error('output must be a new directory')
    command=training_arguments(args)
    print(json.dumps({'recipe':'core-policy-frozen-nnue-v1','arguments':command,
        'training':'Self-play MCTS policy iteration; frozen NNUE; '+('zero-start RM residual with completed returns and TD/CRM' if args.rm_residual else 'no learned critic')+'; no terminal actor',
        'stopping':'Time/round budget, scheduler signal, or runtime/nonfinite error; no playing or teacher-loss gate'},indent=2),flush=True)
    if args.plan_only:return 0
    from chess_app.mcts_training.frozen_rl import main as train
    return train(command)


if __name__=='__main__':raise SystemExit(main())
