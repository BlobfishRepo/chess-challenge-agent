"""Read-only checks of residual-policy influence, saturation and teacher ties."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import torch

from chess_app.mcts.extensive_state import atomic_json
from chess_app.mcts.network import load_checkpoint
from chess_app.mcts.pretrain import load_corpus
from chess_app.mcts.train import sample_predictions


@torch.inference_mode()
def measure(model,samples,*,device='cpu',batch_size=64):
    if not samples:raise ValueError('Policy diagnostics need positions')
    if not hasattr(model,'move_head'):raise ValueError('Residual move head required')
    raw=[];rows=[];model.eval()
    hook=model.move_head.register_forward_hook(lambda module,inputs,output:raw.append(output.squeeze(-1).detach()))
    try:
        for start in range(0,len(samples),batch_size):
            batch=samples[start:start+batch_size]
            logits,values,mask,target=sample_predictions(model,batch,device)
            corrections=raw.pop()
            for i,sample in enumerate(batch):
                scores=corrections[i,:len(sample.actions)]
                transformed=scores.tanh()
                chosen=int(logits[i].masked_fill(~mask[i],-1e9).argmax())
                baseline=max(range(len(sample.actions)),key=lambda a:sample.base_policy[a])
                best=target[i].max()
                rows.append({'raw_mean':float(scores.mean()),'raw_std':float(scores.std(unbiased=False)),
                    'saturated_fraction':float((scores.abs()>3).float().mean()),
                    'mean_tanh_slope':float((1-transformed.square()).mean()),
                    'relative_correction_range':float((transformed.max()-transformed.min())*model.policy_limit*model.policy_scale),
                    'neural_matches_heuristic':float(chosen==baseline),
                    'neural_teacher_exact_argmax':float(chosen==int(target[i].argmax())),
                    'neural_teacher_tie_aware':float(target[i,chosen]>=best-1e-8),
                    'heuristic_teacher_tie_aware':float(target[i,baseline]>=best-1e-8),
                    'neural_teacher_support':float(target[i,chosen]>0)})
    finally:hook.remove()
    return {'positions':len(rows),'equal_position_means':{key:sum(row[key] for row in rows)/len(rows) for key in rows[0]},
        'scope':'Decoder mechanics and reserved teacher support only; not playing strength'}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policies',type=Path,nargs='+',required=True)
    p.add_argument('--corpus',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--positions',type=int,default=512)
    p.add_argument('--threads',type=int,default=2)
    args=p.parse_args(argv)
    if min(args.positions,args.threads)<=0:p.error('Positive counts required')
    torch.set_num_threads(args.threads)
    _,samples,_=load_corpus(args.corpus)
    if not samples:p.error('Corpus has no reserved positions')
    if len(samples)>args.positions:samples=random.Random(2317000000).sample(samples,args.positions)
    args.output.mkdir(parents=True,exist_ok=False)
    atomic_json(args.output/'configuration.json',{'arguments':json.loads(json.dumps(vars(args),default=str)),
        'input_sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in [*args.policies,args.corpus]},
        'network_source_sha256':hashlib.sha256(Path(__file__).with_name('network.py').read_bytes()).hexdigest(),
        'optimization_samples':0,'scope':'Read-only reserved teacher diagnostics'})
    results={}
    for path in args.policies:
        model,_=load_checkpoint(path,device=args.device)
        report=measure(model,samples,device=args.device)
        results[str(path)]=report
        print(path.parent.name,json.dumps(report),flush=True)
    atomic_json(args.output/'summary.json',{'models':results,'playing_strength_validated':False,'optimization_samples':0})
    return 0


if __name__=='__main__':raise SystemExit(main())
