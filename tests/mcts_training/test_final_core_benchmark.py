from collections import Counter

import chess

from chess_app.mcts_training.final_core_benchmark import MODES, scheduled_games, shard_plan
from chess_app.mcts_training.final_core_report import Totals
from chess_app.mcts_training.mirrored_game import MirroredChallengeGame
from chess_app.mcts_training.rollout_opponent import RolloutEvaluator
from chess_app.rl.challenges import PRESETS


def suite(design):
    splits = ["train"] * 50 + ["validation"] * 10 + ["test"] * 10
    return {"design": design, "shards_per_mode": 25, "plan": {
        "pairs": 25, "seed": 99, "options": {}, "candidates": [{"label": "Trained"}],
        "conditions": [{"name": str(i), "split": split} for i, split in enumerate(splits)],
        "rungs": [{"label": str(i)} for i in range(7)],
    }}


def test_full_and_shared_designs_keep_color_pairs_and_coverage():
    for design, mode_games in (("crossed", [24500, 24500, 350]), ("shared", [3500, 3500, 50])):
        plan = suite(design)
        for mode, expected in zip(MODES, mode_games):
            games = list(scheduled_games(plan, mode))
            assert len(games) == expected == len({game[0] for game in games})
            counts = Counter((game[2]["name"], game[4]["label"], game[6]) for game in games)
            assert all(count == counts[rule, opponent, not color] for (rule, opponent, color), count in counts.items())
            assert set(counts.values()) == ({25} if design == "crossed" else {3, 4})
            config, tasks = shard_plan(plan, mode, 7)
            assert {task[5] for task in tasks} == {7}
            assert sum(sum(row.values()) for row in config["planned_by_rung"].values()) == len(tasks)


def test_adherence_counts_rule_failures_and_keeps_cutoffs_out_of_finished_denominator():
    totals = Totals()
    totals.counts['planned'] = 5
    no_search = {role: {'decisions': 0, 'seconds': 0., 'simulations': 0} for role in ('candidate', 'opponent')}
    for outcome, failures in [('win', ('opponent',)), ('draw', ('candidate', 'opponent')), ('truncated', ())]:
        totals.observe({'outcome': outcome, 'rule_losers': failures, 'rm_rules_satisfied': True,
                        'opponent_rm_rules_satisfied': True, 'search_statistics': no_search})
    row = totals.row('both-constrained')
    assert row['candidate_rule_failure_rate'] == .5 and row['opponent_rule_failure_rate'] == 1.
    assert row['candidate_rules_satisfied_at_end'] == 1 and row['opponent_rules_satisfied_at_end'] == 0
    assert row['pending'] == 2 and row['score_finished'] == .75
    assert row['score_min'] == .3 and row['score_max'] == .9


def test_rollout_clones_rule_state_and_uses_uniform_priors():
    game = MirroredChallengeGame(PRESETS['no_queen'], chess.WHITE)
    game.submit_move('e2e4')
    game.submit_move('e7e5')
    game.submit_move('g1f3')
    original = game.snapshot()
    priors, value = RolloutEvaluator(depth=8, seed=4).evaluate(game, original.compliant_moves)
    assert game.snapshot() == original
    assert set(priors) == set(original.compliant_moves) and 'd8h4' not in priors
    assert len(set(priors.values())) == 1 and value in (-1., 0., 1.)
