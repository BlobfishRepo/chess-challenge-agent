"""Terminal-return policy learning with a frozen search-expert mixture.

Condition on the frozen search proposal e and define mu(a|s,e) as
(1-epsilon)*1[a=e] + epsilon*pi(a|s). The recorded behavior probability is
exact for that sampling policy. PPO differentiates this mixture, not MCTS.
Only fresh completed trajectories supply terminal returns; cutoffs are absent.
"""
import math

import chess
import torch

from chess_app.rl.encoding import encode_move


def choose_behavior(game, result, policy, rng, mixture):
    if not 0 <= mixture <= 1:
        raise ValueError('Neural exploration mixture must be in [0,1]')
    # Preserve a solved result instead of throwing away an authoritative proof.
    if not mixture or result.diagnostics.get('solver_root_proof') or len(result.policy) == 1:
        return result.move, None
    moves = tuple(result.policy)
    priors, _ = policy.evaluate(game, moves)
    if set(priors) != set(moves) or any(not math.isfinite(p) or p < 0 for p in priors.values()):
        raise ValueError('Actor policy must cover all compliant moves with finite probabilities')
    total = sum(priors.values())
    if total <= 0:
        raise ValueError('Actor policy has zero mass')
    neural = {move: priors[move] / total for move in moves}
    probabilities = [(1-mixture)*(move == result.move) + mixture*neural[move] for move in moves]
    move = rng.choices(moves, weights=probabilities)[0]
    expert_probability = float(move == result.move)
    behavior = (1-mixture)*expert_probability + mixture*neural[move]
    return move, {'selected_action': encode_move(chess.Move.from_uci(move)),
        'expert_move': result.move, 'played_move': move, 'neural_mix': mixture,
        'neural_probability': neural[move], 'expert_probability': expert_probability,
        'behavior_probability': behavior, 'baseline': float(result.value)}


def terminal_actor_loss(logp, samples, clip=.2):
    """Clipped fresh-data surrogate for the conditional search/actor mixture."""
    if not 0 < clip < 1:
        raise ValueError('Actor clipping must be in (0,1)')
    indices, mixtures, experts, behaviors, advantages = [], [], [], [], []
    for sample in samples:
        info = sample.actor_info
        if sample.target_kind != 'terminal_outcome' or sample.value is None or not info:
            raise ValueError('Actor updates require completed-game outcomes and recorded behavior')
        mix, expert, behavior, baseline = (info[k] for k in
            ('neural_mix','expert_probability','behavior_probability','baseline'))
        if (not all(math.isfinite(x) for x in (mix,expert,behavior,baseline,sample.value))
                or not 0 < mix <= 1 or expert not in (0.,1.) or not 0 < behavior <= 1
                or not -1 <= baseline <= 1 or not -1 <= sample.value <= 1):
            raise ValueError('Invalid terminal actor behavior or return')
        indices.append(sample.actions.index(info['selected_action']))
        mixtures.append(mix); experts.append(expert); behaviors.append(behavior)
        advantages.append(sample.value-baseline)
    selected = logp[torch.arange(len(samples),device=logp.device),
                    torch.tensor(indices,device=logp.device)].exp()
    mixture = selected.new_tensor(mixtures)
    current = (1-mixture)*selected.new_tensor(experts) + mixture*selected
    ratio = current / selected.new_tensor(behaviors)
    advantage = selected.new_tensor(advantages)
    surrogate = torch.minimum(ratio*advantage, ratio.clamp(1-clip,1+clip)*advantage)
    active = (advantage != 0) & (((advantage > 0) & (ratio.detach() <= 1+clip)) |
                                ((advantage < 0) & (ratio.detach() >= 1-clip)))
    return -surrogate.mean(), {'ratio_mean': float(ratio.detach().mean()),
        'nonzero_advantages': int((advantage != 0).sum()),
        'active_advantages': int(active.sum()),
        'clipped_fraction': float(((ratio.detach()-1).abs()>clip).float().mean())}
