"""Zero-start RM residual, potential-coordinate TD and legal-prefix CRM.

Counterfactual transitions are replayed under other TRAINING grammars from the
original initial board/history. Invalid prefixes stop; policy visits and the
source game's terminal return are never copied to a different RM context.
"""
from copy import deepcopy
import io
from pathlib import Path
from types import SimpleNamespace

import chess
import numpy as np
import torch

from chess_app.core import ChessGame
from chess_app.mcts_training.accumulator_value import AccumulatorValueNet,AccumulatorCache
from chess_app.mcts_training.network import tensor_batch
from chess_app.mcts_training.state import clone_game,encode_game_observation,terminal_value
from chess_app.rl.observations import reward_machine_potential

FORMAT='rm-nnue-residual-v1'


def combine(base,delta):
    """tanh(atanh(base)+delta), with exact zero-delta parity and live gradients."""
    change=delta.tanh()
    return (base+change)/(1+base*change)


class RMResidualNet(AccumulatorValueNet):
    def __init__(self,width=64):
        super().__init__(width,grammar_features=True,normalize_context=True)

    def residual(self,observations,white=None,black=None):
        if white is None:white,black=self.accumulators(observations['board'])
        raw=self.logits(observations,white,black).squeeze(-1)
        return 4.*(raw/4.).tanh()

    def prediction(self,observations,base):
        value=combine(base,self.residual(observations))
        # Ordinary chess retains the NNUE backbone exactly at every update.
        return torch.where(observations['rm_global'][:,0]>0,value,base)


def snapshot(model):
    stream=io.BytesIO()
    torch.save({'format':FORMAT,'width':model.width,
        'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()}},stream)
    return stream.getvalue()


def restore(data,device='cpu'):
    document=torch.load(io.BytesIO(data),map_location=device,weights_only=True)
    if document.get('format')!=FORMAT:raise ValueError('Not an RM residual checkpoint')
    model=RMResidualNet(document['width']).to(device)
    model.load_state_dict(document['state_dict'])
    return model


def save(path,model):
    with Path(path).open('xb') as stream:stream.write(snapshot(model))


class RMResidualEvaluator:
    def __init__(self,base,model):
        self.policy,self.model=base,model.eval()
        self.cache=AccumulatorCache(self.model)

    @property
    def root_ply(self):return self.policy.root_ply

    @root_ply.setter
    def root_ply(self,value):self.policy.root_ply=value

    @torch.inference_mode()
    def corrected(self,game,base):
        if not game.rules:return base
        observations=tensor_batch([encode_game_observation(game)],'cpu')
        white,black=self.cache.get(game.board)
        delta=self.model.residual(observations,white[None],black[None])
        if float(delta[0])==0.:return base
        return float(combine(delta.new_tensor(base),delta)[0])

    def evaluate(self,game,moves):
        if game.is_over:return {},terminal_value(game,game.board.turn)
        priors,base=self.policy.evaluate(game,moves)
        return priors,self.corrected(game,base)

    def evaluate_value(self,game):
        if game.is_over:return terminal_value(game,game.board.turn)
        return self.corrected(game,self.policy.evaluate_value(game))


def potential(game,scale):
    if game.is_over or not game.rules:return 0.
    progress=reward_machine_potential(SimpleNamespace(challenge_progress=game._monitor.progress))
    return scale*progress*(1 if game.board.turn==game.challenged_color else -1)


def transitions(record,base,*,grammar=None,name=None,positions=16,shaping_scale=.1):
    """Reconstruct one legal physical prefix; never synthesize an unplayed suffix."""
    counterfactual=grammar is not None
    grammar=record['grammar'] if grammar is None else grammar
    game=clone_game(ChessGame(grammar,record['challenged_color'],record['initial_fen']))
    moves=record['moves'];selected=set(np.linspace(0,max(0,len(moves)-1),min(positions,len(moves)),dtype=int).tolist())
    rows=[];rejected=0
    for ply,uci in enumerate(moves):
        if game.is_over:break
        move=chess.Move.from_uci(uci)
        if move not in game.board.legal_moves:raise ValueError('Physical history is illegal')
        if game.board.turn==game.challenged_color and game._monitor.preview(game._make_event(move)).would_fail:
            if not counterfactual:raise ValueError('Factual history is not compliant')
            rejected+=1;break
        before=clone_game(game);phi=potential(before,shaping_scale)
        result=game.submit_move(move)
        if not result.committed:raise ValueError('Replay action was unexpectedly rejected')
        phi_next=potential(game,shaping_scale)
        if ply not in selected and not game.is_over and phi_next==-phi:continue
        # Terminal transitions and progress changes are retained even between strides.
        if not before.rules:continue
        done=game.is_over
        target=None
        if not counterfactual and record['outcome']=='completed':
            target=0. if record['winner'] is None else 1. if record['winner']==before.board.turn else -1.
        rows.append({'observation':encode_game_observation(before),
            'next_observation':encode_game_observation(game),'base':base.evaluate_value(before),
            'next_base':0. if done else base.evaluate_value(game),
            'reward':terminal_value(game,before.board.turn) if done else 0.,
            'done':done,'potential':phi,'next_potential':phi_next,
            'mc_target':target,'counterfactual':counterfactual,'condition':name or record['challenge'],
            'ply':ply,'history':moves[:ply]})
    if not counterfactual:
        if (record['outcome']=='completed')!=game.is_over:raise ValueError('Factual completion mismatch')
        if game.is_over and game.result.winner!=record['winner']:raise ValueError('Factual winner mismatch')
    return rows,{'transitions':len(rows),'counterfactual':counterfactual,'rejected_prefixes':rejected,
        'condition':name or record['challenge'],'grammar':grammar,
        'terminal_transitions':sum(r['done'] for r in rows),'completed_mc_targets':sum(r['mc_target'] is not None for r in rows)}


def training_data(record,base,specs,*,crm_rules=2,positions=16,shaping_scale=.1):
    rows,stats=transitions(record,base,positions=positions,shaping_scale=shaping_scale)
    reports=[stats]
    eligible=[s for s in specs if s.text not in (record['grammar'],'CHALLENGE()')]
    # Deterministic cycling; only the train split is supplied by the caller.
    if eligible:
        start=record['seed']%len(eligible)
        for offset in range(min(crm_rules,len(eligible))):
            spec=eligible[(start+offset)%len(eligible)]
            extra,report=transitions(record,base,grammar=spec.text,name=spec.name,
                positions=positions,shaping_scale=shaping_scale)
            rows.extend(extra);reports.append(report)
    return rows,reports


def shaped_target(rows,next_values):
    """Undiscounted, alternating-player potential shaping, Phi(terminal)=0.

    V_shaped = V_task - Phi. Unshaping for search retains the task objective.
    With consistent coordinates the potential terms cancel algebraically; this
    does not invent additional terminal information or guarantee faster learning.
    """
    reward=next_values.new_tensor([r['reward'] for r in rows])
    phi=next_values.new_tensor([r['potential'] for r in rows])
    following=next_values.new_tensor([r['next_potential'] for r in rows])
    done=next_values.new_tensor([r['done'] for r in rows])
    return reward-following-phi-(1-done)*(next_values-following)


def update(model,target,optimizer,games,*,rng,steps,batch_size,device):
    games=[g for g in games if g]
    if not games:return {'rm_updates':0,'rm_loss':0.,'rm_mc_samples':0,'rm_td_samples':0,'rm_crm_samples':0,'rm_value_change_abs':0.}
    totals={'rm_updates':0,'rm_loss':0.,'rm_mc_samples':0,'rm_td_samples':0,'rm_crm_samples':0,'rm_value_change_abs':0.}
    model.train();target.eval()
    for _ in range(steps):
        rows=[rng.choice(rng.choice(games)) for _ in range(batch_size)]
        obs=tensor_batch([r['observation'] for r in rows],device)
        base=torch.tensor([r['base'] for r in rows],device=device)
        value=model.prediction(obs,base)
        phi=value.new_tensor([r['potential'] for r in rows])
        with torch.no_grad():
            next_obs=tensor_batch([r['next_observation'] for r in rows],device)
            next_base=value.new_tensor([r['next_base'] for r in rows])
            next_value=target.prediction(next_obs,next_base)
            td=shaped_target(rows,next_value)
            targets=value.new_tensor([r['mc_target'] if r['mc_target'] is not None else 0. for r in rows])-phi
            mc=torch.tensor([r['mc_target'] is not None for r in rows],device=device)
            targets=torch.where(mc,targets,td)
        weights=torch.where(mc,value.new_tensor(1.),value.new_tensor(.25))
        loss=(weights*(value-phi-targets).square()).mean()
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite RM residual objective')
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for old,new in zip(target.parameters(),model.parameters()):old.lerp_(new,.005)
        totals['rm_updates']+=1;totals['rm_loss']+=float(loss.detach())
        totals['rm_value_change_abs']+=float((value-base).abs().mean().detach())
        totals['rm_mc_samples']+=int(mc.sum());totals['rm_td_samples']+=int((~mc).sum())
        totals['rm_crm_samples']+=sum(r['counterfactual'] for r in rows)
    totals['rm_loss']/=steps
    totals['rm_value_change_abs']/=steps
    return totals
