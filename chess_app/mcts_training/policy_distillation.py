"""Supervised policy repair with explicit mate-distance teacher preferences.

Creates a revised corpus; original data/splits are read-only. Centipawn and
mate distances have separate temperatures. No policy fit is labelled as RL.
"""
import argparse
from collections import Counter
from copy import deepcopy
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import chess
import numpy as np
import torch

from chess_app.mcts_training.extensive_state import atomic_json
from chess_app.mcts_training.frozen_rl import canonical_samples
from chess_app.mcts_training.network import load_checkpoint,save_checkpoint
from chess_app.mcts_training.pretrain import load_corpus,save_corpus,measure
from chess_app.mcts_training.research_cycle import policy_loss
from chess_app.rl.encoding import encode_move


def retarget(sample,scores,cp_temperature=80.,mate_temperature=1.):
    if not scores:return sample,False
    if min(cp_temperature,mate_temperature)<=0 or not np.isfinite([cp_temperature,mate_temperature]).all():
        raise ValueError('Finite positive policy temperatures required')
    encoded={encode_move(chess.Move.from_uci(move)):float(score) for move,score in scores.items()}
    if not np.isfinite(list(encoded.values())).all():raise ValueError('Nonfinite teacher score')
    if not set(encoded).issubset(sample.actions):raise ValueError('Teacher scores outside stored legal actions')
    peak=max(encoded.values())
    mating=abs(peak)>=31000
    temperature=mate_temperature if mating else cp_temperature
    weights={action:float(np.exp(max(-40.,(score-peak)/temperature))) for action,score in encoded.items()}
    total=sum(weights.values())
    return replace(sample,probabilities=[weights.get(action,0.)/total for action in sample.actions]),mating


def fit(args):
    from chess_app.mcts_training.run_budget import RunBudget
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(args.threads);torch.manual_seed(args.seed)
    rng=random.Random(args.seed)
    old_train,old_validation,metadata=load_corpus(args.corpus)
    manifest=json.loads(args.manifest.read_text())
    by_split={'train':iter(old_train),'validation':iter(old_validation)}
    revised=[];splits=[];mating={'train':[],'validation':[]};counts=Counter()
    for row in manifest['positions_index']:
        split=row['split']
        sample=next(by_split[split])
        sample,is_mating=retarget(sample,row.get('scores_cp'),args.cp_temperature,args.mate_temperature)
        sample=canonical_samples([sample])[0]
        revised.append(sample);splits.append(split)
        if is_mating:mating[split].append(sample)
        counts[split]+=1;counts[split+'_mate']+=is_mating
    if counts['train']!=len(old_train) or counts['validation']!=len(old_validation):
        raise ValueError('Manifest/corpus split counts disagree')
    new_metadata={**metadata,'policy_target':'separate CP/mate-distance softmax; unscored actions zero',
        'cp_temperature':args.cp_temperature,'mate_temperature_moves':args.mate_temperature,
        'ordinary_actor_context':True,'source_corpus_sha256':hashlib.sha256(args.corpus.read_bytes()).hexdigest()}
    save_corpus(args.output/'teacher.npz',revised,splits,new_metadata)
    train=[s for s,split in zip(revised,splits) if split=='train']
    validation=[s for s,split in zip(revised,splits) if split=='validation']
    if not mating['train'] or not mating['validation']:raise ValueError('Both splits need mate-labelled roots')
    atomic_json(args.output/'configuration.json',{'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        'input_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.policy,args.corpus,args.manifest]},
        'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('network.py'),Path(__file__).with_name('research_cycle.py')]},
        'counts':dict(counts),'supervision':'Stockfish scored teacher policy only; no RL gradients or playing-strength claim',
        'sampling':'half mate roots, half full teacher training roots; original whole-episode splits unchanged'})
    model,_=load_checkpoint(args.policy,device=args.device)
    reference=deepcopy(model).eval()
    for parameter in reference.parameters():parameter.requires_grad_(False)
    for name,parameter in model.named_parameters():parameter.requires_grad_(not name.startswith('value.'))
    parameters=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(parameters,lr=args.learning_rate,weight_decay=1e-4)
    history=[];best_step=0;best_score=float('inf');bad=0;start=perf_counter()
    def evaluate(step,train_loss=None):
        nonlocal best_step,best_score,bad
        all_metrics=measure(model,validation,device=args.device)
        mate_metrics=measure(model,mating['validation'],device=args.device)
        score=all_metrics['policy_kl']+.5*mate_metrics['policy_kl']
        row={'step':step,'seconds':perf_counter()-start,'train_policy_loss':train_loss,
            'teacher_policy_kl':all_metrics['policy_kl'],'teacher_top_move_agreement':all_metrics['teacher_top_move_agreement'],
            'mate_policy_kl':mate_metrics['policy_kl'],'mate_top_move_agreement':mate_metrics['teacher_top_move_agreement'],'objective':score}
        history.append(row)
        if score<best_score-1e-5:
            best_step,best_score,bad=step,score,0
            save_checkpoint(args.output/f'best-{step:06d}.pt',model)
        else:bad+=1
        atomic_json(args.output/'progress.json',{'phase':'supervised_policy_distillation','variant':'mate-aware teacher policy',**row,
            'rl_verified':False,'playing_strength_validated':False})
        print('MATE_POLICY',json.dumps(row),flush=True)
    evaluate(0)
    updates=0
    with RunBudget(args.seconds) as budget:
        for step in range(1,args.updates+1):
            if budget.training_done:break
            batch=rng.choices(train,k=args.batch_size//2)+rng.choices(mating['train'],k=args.batch_size-args.batch_size//2)
            model.train()
            ce,_,_,logp,_=policy_loss(model,batch,args.device)
            with torch.no_grad():_,_,_,ref_logp,_=policy_loss(reference,batch,args.device)
            loss=ce+args.anchor_weight*(ref_logp.exp()*(ref_logp-logp)).sum(1).mean()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite policy distillation objective')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,2.,error_if_nonfinite=True);optimizer.step()
            updates=step
            if step%args.check_every==0 or step==args.updates:
                evaluate(step,float(ce.detach()))
                if bad>=args.patience:break
    save_checkpoint(args.output/'last.pt',model)
    model,_=load_checkpoint(args.output/f'best-{best_step:06d}.pt',device=args.device)
    save_checkpoint(args.output/'policy.pt',model,metadata={'phase':'mate-aware supervised policy','rl_verified':False,'playing_strength_validated':False})
    atomic_json(args.output/'history.json',history)
    with (args.output/'history.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
    summary={'best_step':best_step,'optimizer_updates':updates,'rl_verified':False,'playing_strength_validated':False,
        'counts':dict(counts),'baseline':history[0],'selected':next(row for row in history if row['step']==best_step),
        'scope':'Reserved teacher-policy imitation only; revised targets differ from old KL; conversion/playing tests required'}
    atomic_json(args.output/'summary.json',summary)
    return summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('policy','corpus','manifest','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--device',default='cpu')
    for key,default in [('threads',2),('updates',4096),('batch-size',128),('check-every',128),('patience',6),('seed',2309000000)]:
        p.add_argument('--'+key,type=int,default=default)
    for key,default in [('cp-temperature',80.),('mate-temperature',1.),('learning-rate',1e-4),('seconds',1800.),('anchor-weight',.1)]:
        p.add_argument('--'+key,type=float,default=default)
    args=p.parse_args(argv)
    if min(args.threads,args.updates,args.batch_size,args.check_every,args.patience,args.cp_temperature,args.mate_temperature,args.learning_rate,args.seconds)<=0 or args.anchor_weight<0:
        p.error('Positive counts/budgets/temperatures and nonnegative anchor required')
    fit(args);return 0


if __name__=='__main__':raise SystemExit(main())
