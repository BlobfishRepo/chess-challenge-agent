"""Bounded online MCTS policy improvement around a frozen pretrained NNUE.

Teacher replay and KL-to-initial anchors limit policy forgetting. Terminal
outcomes train a separate auxiliary student head; that head is not deployed as
the chess-value backbone. Neither fit losses nor this job's exit promote weights.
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

import numpy as np
import torch

from chess_app.mcts.extensive_state import atomic_json
from chess_app.mcts.network import load_checkpoint,save_checkpoint,NeuralEvaluator
from chess_app.mcts.parallel_games import freeze_model,restore_model
from chess_app.mcts.research_cycle import policy_loss


def canonical_samples(samples):
    result=[]
    for sample in samples:
        if not np.any(sample.observation['grammar']):
            observation=dict(sample.observation)
            observation['metadata']=observation['metadata'].copy()
            observation['metadata'][1]=observation['metadata'][0]
            sample=replace(sample,observation=observation)
        result.append(sample)
    return result


def training_request(index,specs,seed,ordinary_fraction=1/3):
    from chess_app.mcts.extensive import weighted_schedule
    spec,color=weighted_schedule(index,specs,ordinary_fraction)
    return {'name':spec.name,'grammar':spec.text,'color':color,'seed':seed+index,
            'initial_fen':None,'history':()}


def configure_trainable(model,mode):
    if mode not in ('all','heads','context'):raise ValueError('Unknown trainable scope')
    if mode!='all' and not hasattr(model,'move_head'):raise ValueError('Restricted training needs a residual move head')
    prefixes=('move_head.','value.')+ (('embedding.','grammar.','context.') if mode=='context' else ())
    for name,parameter in model.named_parameters():parameter.requires_grad_(mode=='all' or name.startswith(prefixes))


def outcome_predictions(model,samples,device,head_only=False):
    if not head_only:return policy_loss(model,samples,device)[2]
    hook=model.value.register_forward_pre_hook(lambda module,inputs:(inputs[0].detach(),))
    try:return policy_loss(model,samples,device)[2]
    finally:hook.remove()


def collect(task,deadline):
    from chess_app.mcts import parallel_games
    from chess_app.mcts.frozen_nnue import FrozenNNUEEvaluator,prior_options
    from chess_app.mcts.parallel_games import GameRequest,request_game
    from chess_app.mcts.research_matches import SparsePolicyEvaluator,RootGuidedMCTSAgent,search_config
    from chess_app.mcts.train import collect_game
    model=restore_model(task['snapshot'],'cpu')
    model.value_neural_weight=0.
    policy=SparsePolicyEvaluator(model,None,0.,task['policy_mode'],True)
    value=FrozenNNUEEvaluator(policy,task['nnue'],task['nnue_scale'],**prior_options(task))
    if task.get('tablebase'):
        from chess_app.mcts.syzygy_support import EndgameEvaluator
        value=EndgameEvaluator(value,task['tablebase'])
    request=GameRequest(**task['request'])
    config=search_config(task)
    agent=RootGuidedMCTSAgent(config,value,seed=request.seed)
    actor_rng=random.Random(request.seed+170000003)
    def behavior(game,result):
        from chess_app.mcts.outcome_actor import choose_behavior
        if task.get('tablebase') and not game.rules and len(game.board.piece_map())<=4:
            return result.move,None
        return choose_behavior(game,result,policy.policy,actor_rng,task.get('neural_exploration',0.))
    def stopped():
        stop=parallel_games._worker_stop
        return perf_counter()>=deadline or (stop is not None and stop.is_set())
    samples,record=collect_game(request_game(request),agent,max_plies=task['max_plies'],
        max_seconds=task['game_seconds'],seed=request.seed,knowledge=True,
        exploration_plies=task['exploration_plies'],keep_cutoff_policy=True,stop_requested=stopped,
        behavior_policy=behavior if task.get('neural_exploration',0.) else None)
    record.update(challenge=request.name,grammar=request.grammar,
        evaluator='frozen pretrained Stockfish18 big NNUE; own MCTS',
        endgame_tablebase=task.get('tablebase'),policy_snapshot=task['snapshot_sha256'])
    return canonical_samples(samples),record


def update(model,reference,optimizer,games,teacher,*,rng,steps,batch_size,device,
           teacher_weight=1.,anchor_weight=1.,outcome_weight=.1,value_head_only_grad=False,
           actor_games=None,policy_outcome_weight=0.,actor_clip=.2):
    if not games:raise ValueError('No online search samples')
    outcome_games=[[s for s in game if s.value is not None and s.target_kind=='terminal_outcome'] for game in games]
    outcome_games=[g for g in outcome_games if g]
    totals=Counter()
    totals['terminal_value_observations']=0
    totals['terminal_policy_observations']=0
    totals['active_terminal_policy_observations']=0
    actor_pool=[[s for s in game if s.value is not None and s.target_kind=='terminal_outcome'
                 and s.actor_info and s.actor_info['neural_mix']>0] for game in (actor_games or [])]
    actor_pool=[g for g in actor_pool if g]
    def batch(pool):return [rng.choice(rng.choice(pool)) for _ in range(batch_size)]
    model.train();reference.eval()
    for _ in range(steps):
        online=batch(games)
        ce,kl,_,logp,_=policy_loss(model,online,device)
        with torch.no_grad():_,_,_,ref_logp,_=policy_loss(reference,online,device)
        anchor=(ref_logp.exp()*(ref_logp-logp)).sum(1).mean()
        teacher_batch=rng.choices(teacher,k=batch_size)
        teacher_ce,teacher_kl,_,_,_=policy_loss(model,teacher_batch,device)
        loss=ce+teacher_weight*teacher_ce+anchor_weight*anchor
        outcome_loss=ce.new_zeros(())
        if outcome_games and outcome_weight:
            samples=batch(outcome_games)
            predictions=outcome_predictions(model,samples,device,value_head_only_grad)
            targets=predictions.new_tensor([s.value for s in samples])
            outcome_loss=(predictions-targets).square().mean()
            loss=loss+outcome_weight*outcome_loss
            totals['terminal_value_observations']+=len(samples)
        actor_loss=ce.new_zeros(())
        if actor_pool and policy_outcome_weight:
            from chess_app.mcts.outcome_actor import terminal_actor_loss
            actor_samples=batch(actor_pool)
            actor_logp=policy_loss(model,actor_samples,device)[3]
            actor_loss,actor_stats=terminal_actor_loss(actor_logp,actor_samples,actor_clip)
            loss=loss+policy_outcome_weight*actor_loss
            totals['terminal_policy_observations']+=len(actor_samples)
            totals['active_terminal_policy_observations']+=actor_stats['active_advantages']
            for key,value in actor_stats.items():totals['actor_'+key]+=value
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite online RL objective')
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        for key,value in [('policy_kl',kl),('teacher_policy_kl',teacher_kl),('parent_policy_kl',anchor),('outcome_mse',outcome_loss),('terminal_policy_loss',actor_loss)]:
            totals[key]+=float(value.detach())
        totals['updates']+=1
    counts=('updates','terminal_value_observations','terminal_policy_observations','active_terminal_policy_observations')
    return {key:(value if key in counts else value/steps) for key,value in totals.items()}


def fit(args):
    from chess_app.mcts.datasets import load_datasets,split_specs
    from chess_app.mcts.full_game import pgn_text
    from chess_app.mcts.learning_protocol import scoped_dataset
    from chess_app.mcts.parallel_games import GameCollector
    from chess_app.mcts.pretrain import load_corpus,measure
    from chess_app.mcts.run_budget import RunBudget
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(args.threads);torch.manual_seed(args.seed)
    rng=random.Random(args.seed)
    model,_=load_checkpoint(args.policy,device=args.device)
    model.value_neural_weight=0.
    reference=deepcopy(model).eval()
    for p in reference.parameters():p.requires_grad_(False)
    configure_trainable(model,args.trainable)
    teacher,validation,_=load_corpus(args.corpus)
    teacher,validation=canonical_samples(teacher),canonical_samples(validation)
    document,audit=scoped_dataset(load_datasets(['Core']),args.scope,audit=True)
    specs=split_specs(document,'train')
    atomic_json(args.output/'configuration.json',{'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        'input_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.policy,args.corpus,args.nnue,*([args.tablebase/'manifest.json'] if args.tablebase else [])]},
        'source_sha256':{name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('frozen_rl.py','search.py','frozen_nnue.py','network.py','train.py','outcome_actor.py')},
        'dataset':document,'opening_audit':audit,'terminal_rewards':'authoritative controller +/-1,0; cutoffs have no outcome label',
        'objective':'MCTS visit CE + teacher_weight*teacher CE + anchor_weight*KL(initial||policy) + outcome_weight*terminal student MSE + policy_outcome_weight*fresh terminal mixture PPO',
        'actor_protocol':'Conditional frozen MCTS proposal + neural mixture; recorded exact behavior probability; fresh completed games only; MCTS is not differentiated',
        'frozen_backbone':'Stockfish18 big NNUE; no gradients; static values only; outcome student not used in search',
        'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
        'total_parameters':sum(p.numel() for p in model.parameters()),
        'outcome_gradient_scope':'auxiliary head only' if args.value_head_only_grad else 'all trainable policy/value parameters',
        'scope':'Online development experiment; promotion requires separate frozen playing confirmation'})
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.learning_rate,weight_decay=1e-4)
    save_checkpoint(args.output/'initial.pt',model)
    baseline=measure(model,validation,device=args.device)
    atomic_json(args.output/'baseline.json',baseline)
    replay=[];history=[];attempts=completed=observations=updates=0;stop_reason=None
    terminal_positions=policy_positions=policy_outcome_observations=active_policy_outcomes=actor_label_positions=0
    started=perf_counter();bad_checks=0
    def progress(phase,**extra):
        atomic_json(args.output/'progress.json',{'phase':phase,'variant':args.variant,'iteration':len(history),
            'attempts':attempts,'completed':completed,'optimizer_updates':updates,
            'terminal_label_positions':terminal_positions,'search_policy_positions':policy_positions,
            'terminal_value_observations':observations,'elapsed_seconds':perf_counter()-started,
            'terminal_policy_observations':policy_outcome_observations,
            'active_terminal_policy_observations':active_policy_outcomes,
            'terminal_policy_label_positions':actor_label_positions,
            'policy_outcome_rl_verified':active_policy_outcomes>0 and updates>0,
            'frozen_backbone_weight':1.,'endgame_tablebase':str(args.tablebase) if args.tablebase else None,
            'rl_verified':(observations>0 or active_policy_outcomes>0) and updates>0,
            'playing_strength_validated':False,**extra})
    with RunBudget(args.seconds) as budget,GameCollector(args.workers) as collector, \
            (args.output/'experience.jsonl').open('x') as stream,(args.output/'games.pgn').open('x') as pgn:
        for iteration in range(1,args.rounds+1):
            if budget.training_done:break
            snapshot=freeze_model(model)
            snapshot_hash=hashlib.sha256(snapshot).hexdigest()
            progress('collecting_training_games',current_round=iteration)
            tasks=[]
            fresh_games=[]
            for index in range(args.games_per_round):
                number=attempts+index
                request=training_request(number,specs,args.seed,args.ordinary_fraction)
                tasks.append(({'snapshot':snapshot,'snapshot_sha256':snapshot_hash,'request':request,
                    **{key:getattr(args,key) for key in ('nnue_scale','policy_mode','variant','simulations','move_seconds','max_plies','game_seconds','exploration_plies','neural_exploration','c_puct','reuse_tree','solve_tree','minimax_weight','extend_checks','fpu_parent','fpu_reduction','ab_mode','ab_depth','ab_nodes','ab_every','ab_seconds','ab_weight')},
                    'nnue':str(args.nnue),'tablebase':str(args.tablebase) if args.tablebase else None,
                    'nnue_prior_weight':args.nnue_prior_weight,'nnue_prior_temperature':args.nnue_prior_temperature},budget.deadline))
            for _,(samples,record) in collector.run_tasks(collect,tasks,budget=budget,label=f'Frozen NNUE self-play round {iteration}'):
                attempts+=1;completed+=record['outcome']=='completed'
                policy_positions+=len(samples)
                terminal_positions+=sum(s.value is not None and s.target_kind=='terminal_outcome' for s in samples)
                actor_label_positions+=sum(s.value is not None and s.target_kind=='terminal_outcome' and s.actor_info is not None for s in samples)
                stream.write(json.dumps(record)+'\n');stream.flush()
                pgn.write(pgn_text(record,event='Frozen NNUE online MCTS RL'));pgn.flush()
                if samples:replay.append(samples);fresh_games.append(samples)
                replay=replay[-args.replay_games:]
                progress('collecting_training_games',current_round=iteration)
                print('GAME',attempts,record['outcome'],len(record['moves']),'plies',len(samples),'targets',flush=True)
            if budget.training_done or not replay:break
            progress('optimizing',current_round=iteration)
            losses=update(model,reference,optimizer,replay,teacher,rng=rng,steps=args.updates_per_round,
                batch_size=args.batch_size,device=args.device,teacher_weight=args.teacher_weight,
                anchor_weight=args.anchor_weight,outcome_weight=args.outcome_weight,
                value_head_only_grad=args.value_head_only_grad,actor_games=fresh_games,
                policy_outcome_weight=args.policy_outcome_weight,actor_clip=args.actor_clip)
            updates+=losses['updates'];observations+=losses['terminal_value_observations']
            policy_outcome_observations+=losses['terminal_policy_observations']
            active_policy_outcomes+=losses['active_terminal_policy_observations']
            measured=measure(model,validation,device=args.device)
            row={'iteration':iteration,'attempts':attempts,'completed':completed,'elapsed_seconds':perf_counter()-started,
                'terminal_policy_label_positions':actor_label_positions,
                'collected_terminal_positions':terminal_positions,'collected_policy_positions':policy_positions,
                **losses,'reserved_teacher_policy_kl':measured['policy_kl']}
            history.append(row)
            save_checkpoint(args.output/f'iteration-{iteration:04d}.pt',model,optimizer=optimizer,
                metadata={'frozen_nnue_sha256':hashlib.sha256(args.nnue.read_bytes()).hexdigest(),'playing_strength_validated':False})
            atomic_json(args.output/f'iteration-{iteration:04d}.json',row)
            bad_checks=bad_checks+1 if measured['policy_kl']>baseline['policy_kl']+args.max_teacher_regression else 0
            progress('round_complete',latest=row,teacher_regression_bad_checks=bad_checks)
            print('ROUND',json.dumps(row),flush=True)
            if bad_checks>=args.patience:stop_reason='teacher_policy_regression';break
        stop_reason=stop_reason or budget.reason
    save_checkpoint(args.output/'final.pt',model,optimizer=optimizer)
    with (args.output/'history.csv').open('x',newline='') as stream:
        if history:
            writer=csv.DictWriter(stream,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
    summary={'attempts':attempts,'completed':completed,'optimizer_updates':updates,
        'terminal_label_positions':terminal_positions,'search_policy_positions':policy_positions,
        'terminal_value_observations':observations,'rl_verified':(observations>0 or active_policy_outcomes>0) and updates>0,
        'terminal_policy_observations':policy_outcome_observations,
        'active_terminal_policy_observations':active_policy_outcomes,
        'terminal_policy_label_positions':actor_label_positions,
        'policy_outcome_rl_verified':active_policy_outcomes>0 and updates>0,
        'observation_count_scope':'Optimizer outcome samples include replay/resampling; label-position counts count collected trajectory positions',
        'stop_reason':stop_reason,'frozen_backbone_weight':1.,'endgame_tablebase':str(args.tablebase) if args.tablebase else None,
        'playing_strength_validated':False,
        'final_validation':measure(model,validation,device=args.device),
        'scope':'Teacher/outcome/visit fitting diagnostics only; no claim of playing gain before frozen comparison'}
    atomic_json(args.output/'summary.json',summary);progress('stopped',**summary)
    return summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('policy','corpus','nnue','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--tablebase',type=Path)
    p.add_argument('--ordinary-fraction',type=float,default=1/3)
    p.add_argument('--variant',choices=['mcts','hybrid'],default='mcts')
    p.add_argument('--scope',choices=['standard','core-small','core'],default='standard')
    p.add_argument('--policy-mode',choices=['all','root','heuristic'],default='root')
    p.add_argument('--trainable',choices=['all','heads','context'],default='all')
    p.add_argument('--value-head-only-grad',action='store_true')
    p.add_argument('--neural-exploration',type=float,default=0.)
    p.add_argument('--policy-outcome-weight',type=float,default=0.)
    p.add_argument('--actor-clip',type=float,default=.2)
    p.add_argument('--device',default='cpu')
    p.add_argument('--reuse-tree',action='store_true')
    p.add_argument('--solve-tree',action='store_true')
    p.add_argument('--fpu-parent',action='store_true')
    for name,default in [('threads',2),('rounds',4),('games-per-round',8),('workers',8),('simulations',128),
        ('max-plies',768),('updates-per-round',8),('batch-size',64),('replay-games',64),('exploration-plies',12),('patience',2)]:
        p.add_argument('--'+name,type=int,default=default)
    for name,default in [('seconds',7200.),('game-seconds',600.),('move-seconds',0.),('nnue-scale',400.),('c-puct',1.5),('minimax-weight',0.),('fpu-reduction',.2),
        ('learning-rate',2e-5),('teacher-weight',1.),('anchor-weight',1.),('outcome-weight',.1),('max-teacher-regression',.05)]:
        p.add_argument('--'+name,type=float,default=default)
    p.add_argument('--seed',type=int,default=2308000000)
    from chess_app.mcts.research_matches import add_tactical_arguments,search_config
    add_tactical_arguments(p)
    from chess_app.mcts.frozen_nnue import add_prior_arguments,prior_options
    add_prior_arguments(p)
    args=p.parse_args(argv)
    import math
    if (not math.isfinite(args.neural_exploration) or not 0<=args.neural_exploration<=1
            or not math.isfinite(args.policy_outcome_weight) or args.policy_outcome_weight<0
            or not 0<args.actor_clip<1):p.error('Invalid terminal actor parameters')
    if args.policy_outcome_weight and not args.neural_exploration:p.error('Terminal actor updates require a positive neural exploration mixture')
    prior_options(vars(args))
    if not 0<=args.ordinary_fraction<1:p.error('ordinary-fraction must be in [0,1)')
    search_config(vars(args))
    if min(args.rounds,args.games_per_round,args.workers,args.simulations,args.max_plies,args.updates_per_round,
        args.batch_size,args.replay_games,args.patience,args.threads,args.seconds,args.game_seconds,args.nnue_scale,args.learning_rate)<=0:
        p.error('Counts and budgets must be positive')
    if min(args.move_seconds,args.exploration_plies,args.teacher_weight,args.anchor_weight,args.outcome_weight,args.max_teacher_regression)<0:
        p.error('Loss weights and optional budgets must be nonnegative')
    fit(args)
    return 0


if __name__=='__main__':raise SystemExit(main())
