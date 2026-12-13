"""Read-only training diagnostics, live dashboard, and create-only paper exports.

Run directly with python -m chess_app.mcts_training.reporting; no GPU or torch import is needed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import statistics
import tempfile

FULL_GAME_PROFILES = {"full-starting-board-policy-v1", "full-starting-board-policy-value-v2"}


def plotting_available():
    # A headless server needs no display; keep the font cache out of the checkout.
    if "MPLCONFIGDIR" not in os.environ:
        os.environ["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="mcts-plot-config-")
    try:
        import matplotlib
    except ImportError as error:
        raise ValueError("Install plotting extras: python -m pip install -r chess_app/mcts_training/requirements-plots.txt") from error
    matplotlib.use("Agg")
    import matplotlib.pyplot  # Validate the rendering dependencies before training starts.
    return matplotlib


def _number(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def _mean(values):
    values = [value for value in values if value is not None]
    return statistics.mean(values) if values else None


def load_run(run: Path, evaluations=(), *, include_default_evaluation=True):
    """Read small iteration reports, never checkpoints or the large experience trace."""
    run = Path(run).resolve()
    if not run.is_dir():
        raise ValueError(f"Training run not found: {run}")
    if not (run / "protocol.json").is_file() and not (run / "configuration.json").is_file():
        seeds = list(run.glob("seed-*/protocol.json"))
        if seeds:
            # Collection viewers follow the most recently started seed, not
            # the best-performing seed. Resolve again on every refresh.
            return load_run(max(seeds, key=lambda path: path.stat().st_mtime_ns).parent, evaluations,
                            include_default_evaluation=include_default_evaluation)
    if (run / "protocol.json").is_file() and not (run / "configuration.json").is_file():
        if evaluations:
            raise ValueError("Use five_challenge_report for five-challenge evaluation exports")
        from chess_app.mcts_training.five_challenge_live import load_live_run
        return load_live_run(run)
    sources, warnings = {}, []

    def read(path):
        raw = path.read_bytes()
        sources[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw.decode("utf-8-sig"))

    config = read(run / "configuration.json") if (run / "configuration.json").is_file() else {}
    initial = read(run / "initial_validation.json") if (run / "initial_validation.json").is_file() else {}
    initial_policy = read(run / "policy_validation_initial.json") if (run / "policy_validation_initial.json").is_file() else None
    mode = config.get("value_evaluator", "unknown")
    # Older runs recorded mode only indirectly through their parent configuration.
    if mode == "unknown" and (run / "summary.json").is_file():
        mode = read(run / "summary.json").get("value_evaluator", "unknown")
    rows, episodes, challenge_counts, reasons = [], [], defaultdict(Counter), Counter()
    latest_value_validation = {}
    files = sorted((p for p in run.glob("iteration-*.json") if p.stem[10:].isdigit()),
                   key=lambda p: int(p.stem[10:]))
    updates, attempts, seen_iterations = 0, 0, set()
    for path in files:
        try:
            record = read(path)
        except json.JSONDecodeError:
            if path != files[-1]:
                raise ValueError(f"Invalid completed iteration report: {path}")
            sources.pop(str(path), None)
            warnings.append(f"Skipped incomplete newest report: {path.name}")
            continue
        iteration = record["iteration"]
        if iteration in seen_iterations or iteration < 1:
            raise ValueError("Iteration reports need unique positive iteration numbers")
        seen_iterations.add(iteration)
        games = record.get("episodes", [])
        losses, phase = record.get("losses", {}), record.get("phase_seconds", {})
        value_validation = record.get("value_validation") or {}
        latest_value_validation = value_validation or latest_value_validation
        policy_validation = record.get("policy_validation") or {}
        updates += losses.get("updates", 0)
        attempts += len(games)
        completed = sum(game.get("outcome") == "completed" for game in games)
        targets = Counter()
        total_plies = 0
        for index, game in enumerate(games, 1):
            name = game.get("challenge", "unknown")
            outcome = game.get("outcome", "unknown")
            n_plies = len(game.get("moves", []))
            total_plies += n_plies
            challenge_counts[name]["attempts"] += 1
            challenge_counts[name][outcome] += 1
            reason = game.get("reason") or game.get("cutoff") or "unknown"
            reasons[reason] += 1
            if (reason in {"challenge_violation", "no_compliant_moves"}
                    and game.get("winner") is not None
                    and game.get("winner") != game.get("challenged_color")):
                challenge_counts[name]["rm_losses"] += 1
            # Reconstruct only label COUNTS from verified episode summaries. No
            # fabricated targets for cutoffs; teacher estimates are excluded.
            count = game.get("samples", 0)
            if game.get("training_value_targets") is not None:
                targets.update(game["training_value_targets"])
            elif outcome == "completed" and count:
                winner = game.get("winner")
                if winner is None:
                    targets["draw"] += count
                elif game.get("initial_fen"):
                    white_to_move = game["initial_fen"].split()[1] == "w"
                    wins = (count + 1) // 2 if winner == white_to_move else count // 2
                    targets["win"] += wins
                    targets["loss"] += count - wins
            episodes.append({"iteration": iteration, "game": index, "challenge": name,
                             "outcome": outcome, "termination": reason, "plies": n_plies,
                             "seconds": game.get("seconds"), "samples": count,
                             "retained_training_samples": game.get("retained_training_samples", count),
                             "reserved_training_exclusions": game.get("reserved_training_exclusions", 0),
                             "challenged_color": game.get("challenged_color"), "winner": game.get("winner"),
                             **{key: _number((game.get("reward_diagnostics") or {}).get(key)) for key in (
                                 "terminal_return", "novelty_bonus", "rm_transition_reward", "progress_final",
                                 "progress_gain", "rollouts", "rollout_plies", "rollout_terminals", "rollout_rm_failures",
                                 "shaping_return", "subgoals_completed", "subgoals_total", "subgoal_completion")}})
        game_seconds = phase.get("self_play", sum(game.get("seconds", 0) for game in games))
        accuracy = record.get("policy_only_validation", {}).get("accuracy")
        reward_rows = [game.get("reward_diagnostics") or {} for game in games]
        returns = [_number(r.get("terminal_return")) for game, r in zip(games, reward_rows)
                   if game.get("outcome") == "completed"]
        returns = [value for value in returns if value is not None]
        rm_losses = sum(game.get("reason") in {"challenge_violation", "no_compliant_moves"}
                        and game.get("winner") is not None and game.get("winner") != game.get("challenged_color")
                        for game in games)
        q_decisions = sum(g.get("search_q_decisions", 1) for g in games if _number(g.get("search_q_mean")) is not None)
        rows.append({"iteration": iteration, "optimizer_updates": losses.get("updates", 0),
                     "search_q_mean": (sum(g["search_q_mean"] * g.get("search_q_decisions", 1) for g in games
                        if _number(g.get("search_q_mean")) is not None) / q_decisions if q_decisions else None),
                     "parameter_change_l2": _number(record.get("parameter_change_l2")),
                     "novelty_weight": _mean([_number(r.get("novelty_weight")) for r in reward_rows]),
                     "novelty_memory_entries": record.get("novelty_memory_entries"),
                     "cumulative_updates": updates, "attempts": len(games), "cumulative_attempts": attempts,
                     "policy_cross_entropy": _number(losses.get("policy_loss")),
                     "full_game_policy_cross_entropy": _number(losses.get("full_game_policy_loss")),
                     "auxiliary_policy_cross_entropy": _number(losses.get("auxiliary_policy_loss")),
                     "auxiliary_loss_fraction": _number(losses.get("auxiliary_loss_fraction")),
                     "auxiliary_observations": losses.get("auxiliary_observations"),
                     "policy_kl": _number(losses.get("policy_kl")),
                     "target_entropy": _number(losses.get("target_entropy")),
                     "value_mse": _number(losses.get("value_loss")),
                     "value_observations": losses.get("value_observations"),
                     "value_training_games": record.get("value_training_games"),
                     "value_validation_neural_mse": _number(value_validation.get("neural_mse")),
                     "value_validation_heuristic_mse": _number(value_validation.get("heuristic_mse")),
                     "value_validation_zero_mse": _number(value_validation.get("zero_mse")),
                     "value_validation_games": value_validation.get("games"),
                     "value_search_weight": record.get("value_search_weight"),
                     "value_gate_passed": value_validation.get("gate", {}).get("passed"),
                     "mate_accuracy": _number(accuracy), "completed": completed,
                     "truncated": sum(game.get("outcome") == "truncated" for game in games),
                     "completion_rate": completed / len(games) if games else None,
                     "mean_plies": _mean([len(game.get("moves", [])) for game in games]),
                     "self_play_seconds": game_seconds,
                     "self_play_seconds_per_ply": game_seconds / total_plies if total_plies else None,
                     "optimization_seconds": _number(phase.get("optimization")),
                     "validation_seconds": _number(phase.get("value_validation", phase.get("mate_validation"))),
                     "elapsed_seconds": _number(record.get("elapsed_seconds")),
                     "replay_samples": record.get("replay_samples"),
                     "teacher_samples": record.get("teacher_replay_samples"),
                     "fixed_train_ce": _number(policy_validation.get("training_reference", {}).get("cross_entropy")),
                     "fixed_validation_ce": _number(policy_validation.get("validation", {}).get("cross_entropy")),
                     "fixed_train_kl": _number(policy_validation.get("training_reference", {}).get("policy_kl")),
                     "fixed_validation_kl": _number(policy_validation.get("validation", {}).get("policy_kl")),
                     "reserved_exclusions": record.get("reserved_self_play_exclusions", 0),
                     "target_win": targets["win"], "target_draw": targets["draw"], "target_loss": targets["loss"],
                     "terminal_return": _mean(returns),
                     "return_wins": sum(value > 0 for value in returns),
                     "return_draws": sum(value == 0 for value in returns),
                     "return_losses": sum(value < 0 for value in returns),
                     "return_missing": completed - len(returns),
                     "subgoal_completion": _mean([_number(r.get("subgoal_completion")) for r in reward_rows]),
                     "subgoal_games": sum(_number(r.get("subgoal_completion")) is not None for r in reward_rows),
                     "shaping_return": _mean([_number(r.get("shaping_return")) for r in reward_rows]),
                     "novelty_bonus": _mean([_number(r.get("novelty_bonus")) for r in reward_rows]),
                     "rm_transition_reward": _mean([_number(r.get("rm_transition_reward")) for r in reward_rows]),
                     "progress_final": _mean([_number(r.get("progress_final")) for r in reward_rows]),
                     "progress_gain": _mean([_number(r.get("progress_gain")) for r in reward_rows]),
                     "rm_failure_rate": rm_losses / len(games) if games else None,
                     "rollouts_per_decision": (sum(r.get("rollouts", 0) for r in reward_rows) / total_plies
                                               if total_plies and any("rollouts" in r for r in reward_rows) else None),
                     "rollout_plies": (sum(r.get("rollout_plies", 0) for r in reward_rows)
                                       if any("rollout_plies" in r for r in reward_rows) else None)})
    challenge_rows = [{"challenge": name, "attempts": counts["attempts"],
                       "completed": counts["completed"], "truncated": counts["truncated"],
                       "rm_losses": counts["rm_losses"],
                       "rm_failure_rate": counts["rm_losses"] / counts["attempts"],
                       "completion_rate": counts["completed"] / counts["attempts"]}
                      for name, counts in sorted(challenge_counts.items())]
    evaluation_rows = []
    strength_rows = []
    for path in sorted(run.glob("benchmarks/iteration-*/summary.json")):
        try:
            benchmark = read(path)
        except json.JSONDecodeError:
            sources.pop(str(path), None)
            warnings.append(f"Skipped incomplete benchmark: {path.parent.name}")
            continue
        for name, match in benchmark["matches"].items():
            for challenge, summary in [("all", match["summary"]), *match["by_challenge"].items()]:
                interval = match.get("score_interval") if challenge == "all" else summary.get("score_interval")
                strength_rows.append({"iteration": benchmark["iteration"], "benchmark": name, "challenge": challenge,
                    "score": summary["score_all"], "completion_rate": summary["completion_rate"],
                    "lower": interval["lower"] if interval else None, "upper": interval["upper"] if interval else None,
                    **{key: summary.get(key, 0) for key in ("games", "wins", "draws", "losses", "truncated", "agent_errors")}})
    evaluations = list(evaluations)
    if include_default_evaluation and config.get("profile") in FULL_GAME_PROFILES:
        automatic = run / config["evaluation_path"]
        if automatic.is_file() and automatic.resolve() not in {Path(p).resolve() for p in evaluations}:
            evaluations.append(automatic)
    for evaluation in evaluations:
        evaluation = Path(evaluation).resolve()
        report = read(evaluation)
        if report.get("evaluation_complete") is False:
            warnings.append("Final full-game evaluation is incomplete; configurations may have unequal coverage")
        for opponent, match in report.get("matches", {}).items():
            for challenge, summary in match.get("by_challenge", {"all": match["summary"]}).items():
                evaluation_rows.append({"report": evaluation.name, "opponent": opponent, "challenge": challenge,
                                        **{key: summary.get(key, 0) for key in
                                           ("games", "wins", "draws", "losses", "truncated", "agent_errors")}})
    notes = ["Single-run training diagnostics; no across-seed confidence interval is available.",
             "Policy losses mix self-play and teacher replay; target/data distributions change between iterations.",
             "Completion includes chess and reward-machine terminations; it does not mean challenge success.",
             "Mate accuracy reuses a synthetic mate-in-one development set; it is not general chess strength.",
             "Self-play label counts are positions, not game wins; cutoffs provide no labels.",
             "Raw iteration means are plotted without smoothing; missing legacy metrics remain missing."]
    if config.get("exploration"):
        notes.extend([
            "Terminal return is averaged over completed games from the challenged player's perspective; cutoffs are excluded, not draws.",
            "Novelty, RM transition totals and progress are separate diagnostics, not additions to the plotted terminal return. Exploration diagnostics include cutoff trajectories.",
            "Rollout/progress/novelty advice changes root priors and hence policy targets; true terminal rewards and value targets remain unchanged.",
            "Novelty counts real training visits only; bonuses decay across iterations and are disabled during evaluation. Numeric-deadline similarity is heuristic.",
            "Shaping return is a sum of selected-move mean rollout-score contributions on challenged-player turns, after score clipping and before prior normalization. It is search advice, not an extra terminal payoff or policy-invariant shaped return. Older uninstrumented runs remain missing.",
            "Subgoal completion averages achieved sequence stages, prerequisites and one-time objectives / applicable total per episode, including partial cutoff trajectories. Safety-only tasks have no subgoal denominator and are excluded, not assigned zero. This does not establish challenge survival.",
            "Challenge-failure rate uses all attempted games as its denominator. A cutoff is unresolved, not evidence of survival; consult the outcome/cutoff plot alongside this rate.",
        ])
    if mode == "heuristic":
        notes.append("Value MSE measures the fixed heuristic against training targets; the value head is disabled.")
    elif mode == "unknown":
        notes.append("Legacy run does not identify its value evaluator. Do not assume its value head was trained.")
    if evaluations:
        notes.append("Evaluation outcomes include cutoffs separately; no Elo or uncomputed confidence bounds are implied.")
    if initial_policy:
        notes.append("Fixed train-reference/validation curves use a reserved teacher-imitation development split, not a new blind test.")
    if strength_rows:
        notes.append("Checkpoint score gives cutoffs zero credit. Error bars are conservative pointwise 95% color-pair Hoeffding intervals, not Elo or across-seed variability.")
    if config.get("profile") in FULL_GAME_PROFILES:
        notes = [note for note in notes if not any(text in note for text in
                 ("Policy losses mix", "Mate accuracy reuses", "cutoffs provide no labels", "Value MSE measures",
                  "Novelty counts real training visits only"))]
        notes.extend([
            "Every trajectory starts with all 32 pieces on the standard board. Rules are active from the first ply; colors alternate in a balanced challenge cycle.",
            ("MCTS visits train policy on all trajectories; only completed training games train neural values. Held-out reference games and auxiliary proofs never enter value replay. Search starts at zero neural weight and uses a development-gated blend. No TD learning."
             if config.get("value_learning_enabled") else
             "MCTS visit targets from completed and unfinished games train the policy. Cutoffs have no terminal result or outcome target; the value head is disabled."),
            "Search Q is mean selected-edge W/N from the player-to-move perspective on changing played positions. It is not TD Q-learning or a fixed-position strength test.",
            "Weight-change L2 confirms parameter changes, not improved chess. Only frozen-opponent evaluation can demonstrate a performance change.",
            "No proof/witness agreement metric applies to full games. Blank mate and fixed-teacher panels are not measurements for this profile.",
        ])
        if config.get("auxiliary_replay"):
            weight = config["auxiliary_replay"]["loss_fraction"]
            notes.append(f"Policy objective: {1-weight:.0%} full-game MCTS targets plus {weight:.0%} training-only endgame proofs. Source cross-entropies are reported separately; losses do not measure playing strength. Prior endgame development/test groups are excluded from new replay inputs.")
        if config.get("value_learning_enabled"):
            notes.append("Value development games are held out by trajectory and seed, not by board; common opening positions overlap. MSE averages games within conditions, then conditions. Labels describe frozen-reference play, not optimal winning probabilities. Repeated gate checks are development selection, not an independent final strength test.")
        if config.get("search", {}).get("rollout_policies") and config["search"].get("rollout_weight"):
            notes.append("Bounded root rollout continuations guide priors before real MCTS simulations. Rollout work is counted separately from visits and measured wall time; exact game outcomes are unchanged.")
        if config.get("exploration", {}).get("novelty_weight"):
            notes.append("Training-only count-based novelty guides root priors on the challenged side. Its initial weight decays linearly over the wall-time training budget, sampled before each game. Counts persist across real training games; rollouts and auxiliary replay never increment them. Evaluation uses no novelty memory or bonus. Logged visited-state bonuses remain separate from terminal return and can differ from clipped rollout advice.")
    return {"run": run.name, "configuration": config, "value_evaluator": mode,
            "initial_mate_accuracy": _number(initial.get("accuracy")), "iterations": rows,
            "initial_policy_validation": initial_policy, "strength": strength_rows,
            "value_validation": latest_value_validation,
            "episodes": episodes, "challenges": challenge_rows,
            "termination_reasons": dict(sorted(reasons.items())), "evaluations": evaluation_rows,
            "notes": notes, "warnings": warnings, "source_sha256": sources}


def dashboard_html(data):
    name = "five_challenge_dashboard.html" if data.get("run_type") == "five_challenge" else "training_dashboard.html"
    template = Path(__file__).with_name(name).read_text(encoding="utf-8")
    payload = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    return template.replace("__TRAINING_DATA__", payload)


def _draw_panel(ax, name, data):
    from matplotlib.ticker import MaxNLocator

    rows = data["iterations"]
    x = [row["iteration"] for row in rows]
    colors = ["#2166ac", "#ef8a62", "#439676"]

    def line(key, label, color=colors[0], scale=1):
        points = [(row["iteration"], row[key] * scale) for row in rows if row.get(key) is not None]
        if points:
            ax.plot(*zip(*points), marker="o", markersize=3, linewidth=1.4, label=label, color=color)

    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    ax.set_xlabel("Training iteration")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if name in {"completion", "targets"}:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    if name == "policy":
        line("policy_cross_entropy", "Cross-entropy")
        if data["configuration"].get("auxiliary_replay"):
            line("full_game_policy_cross_entropy", "Full-game targets", colors[1])
            line("auxiliary_policy_cross_entropy", "Auxiliary training proofs", colors[2])
        else:
            line("policy_kl", "Target-to-policy KL", colors[1])
        ax.set(title="Policy fit on training replay", ylabel="Nats")
        ax.legend(frameon=False, fontsize=8)
    elif name == "value":
        line("value_mse", "Value error", "#666666" if data["value_evaluator"] == "heuristic" else colors[0])
        label = "Fixed heuristic error (not trained)" if data["value_evaluator"] == "heuristic" else "Value prediction error"
        if data["value_evaluator"] == "unknown":
            label = "Value error (legacy evaluator unknown)"
        ax.set(title=label, ylabel="Training mean squared error")
    elif name == "search_q":
        line("search_q_mean", "Selected edge W/N (changing played positions)")
        ax.set(title="Search Q during full-game training (no TD learning)", ylabel="Mean search Q", ylim=(-1.05, 1.05))
    elif name == "parameter_change":
        line("parameter_change_l2", "Distance from initial weights")
        ax.set(title="Model parameter changes", ylabel="L2 distance (not playing strength)")
    elif name == "value_validation":
        line("value_validation_neural_mse", "Neural value")
        line("value_validation_heuristic_mse", "Fixed heuristic", colors[1])
        line("value_validation_zero_mse", "Always zero", colors[2])
        ax.set(title="Held-out reference-game value error", ylabel="Game/condition-balanced MSE")
        ax.legend(frameon=False, fontsize=8)
    elif name == "value_blend":
        line("value_search_weight", "Gated neural search share", scale=100)
        ax.set(title="Neural share of search evaluation", ylabel="Percent", ylim=(0, 100))
    elif name == "value_calibration":
        bins = data.get("value_validation", {}).get("calibration", [])
        ax.plot([-1, 1], [-1, 1], color="#999999", linestyle="--")
        if bins:
            ax.scatter([b["prediction"] for b in bins], [b["outcome"] for b in bins],
                       s=[min(180, 15 + b["count"]) for b in bins], color=colors[0])
        else:
            ax.text(0, 0, "No completed development outcomes", ha="center")
        ax.set(title="Held-out value calibration (reference outcomes)", xlabel="Mean predicted outcome utility",
               ylabel="Mean observed outcome utility", xlim=(-1.05, 1.05), ylim=(-1.05, 1.05))
    elif name == "novelty_weight":
        line("novelty_weight", "Mean per-game novelty weight")
        ax.set(title="Training novelty weight (linear time decay)", ylabel="Search-advice coefficient")
        ax.set_ylim(bottom=0)
    elif name == "mates":
        line("mate_accuracy", "Policy only", scale=100)
        if data["initial_mate_accuracy"] is not None:
            ax.scatter([0], [100 * data["initial_mate_accuracy"]], marker="s", color=colors[1], label="Before training")
        ax.set(title="Mate-in-one development diagnostic", ylabel="Accuracy (%)", ylim=(0, 105))
    elif name == "rewards":
        line("terminal_return", "Terminal return (completed only)")
        line("novelty_bonus", "Training novelty bonus", colors[1])
        ax.set(title="Separate task return and exploration bonus", ylabel="Mean per episode")
        ax.legend(frameon=False, fontsize=8)
    elif name in {"terminal_return", "challenge_failure_rate", "subgoal_completion", "shaping_return", "novelty_bonus"}:
        key, title, label, ylabel, bounds = {
            "terminal_return": ("terminal_return", "Terminal return", "Completed games only", "Mean return (challenged player)", (-1.05, 1.05)),
            "challenge_failure_rate": ("rm_failure_rate", "Challenge-failure rate", "RM failures / all attempts", "Failure rate", (0, 1.05)),
            "subgoal_completion": ("subgoal_completion", "Structural subgoal completion", "Applicable episodes only", "Mean completed fraction", (0, 1.05)),
            "shaping_return": ("shaping_return", "Shaping guidance along played moves", "Selected-move rollout advice", "Mean guidance sum / episode", None),
            "novelty_bonus": ("novelty_bonus", "Training novelty bonus", "Real training trajectories", "Mean bonus sum / episode", None),
        }[name]
        if any(row.get(key) is not None for row in rows):
            line(key, label)
            ax.legend(frameon=False, fontsize=8)
        else:
            ax.text(.5, .5, "Not recorded / no applicable episodes", transform=ax.transAxes,
                    ha="center", va="center", color="#666666", wrap=True)
        ax.set(title=title, ylabel=ylabel)
        if bounds:
            ax.set_ylim(*bounds)
    elif name == "terminal_outcomes":
        bottom = [0] * len(rows)
        for key, label, color in (("return_wins", "Wins", colors[2]), ("return_draws", "Draws", "#bbbbbb"),
                                  ("return_losses", "Losses", colors[1]), ("truncated", "Cutoffs", "#9e85b8"),
                                  ("return_missing", "Return not recorded", "#dddddd")):
            values = [row[key] for row in rows]
            if any(values):
                ax.bar(x, values, bottom=bottom, color=color, label=label)
                bottom = [a + b for a, b in zip(bottom, values)]
        ax.set(title="Terminal outcomes and cutoffs", ylabel="Episodes (challenged player)")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        if any(bottom):
            ax.legend(frameon=False, fontsize=8)
    elif name == "rm_rewards":
        line("progress_final", "Final structural progress")
        line("rm_failure_rate", "RM failure / attempt", colors[1])
        line("progress_gain", "Positive progress changes", colors[2])
        ax.set(title="Reward-machine diagnostics", ylabel="Episode mean / rate")
        ax.legend(frameon=False, fontsize=8)
    elif name == "rm_transition_rewards":
        line("rm_transition_reward", "Raw monitor rewards (not optimized)")
        ax.set(title="Raw RM transition reward audit", ylabel="Mean sum per episode")
        ax.legend(frameon=False, fontsize=8)
    elif name == "rollouts":
        line("rollouts_per_decision", "Root continuations / decision")
        ax.set(title="Actual rollout computation", ylabel="Mean continuations per decision")
    elif name == "completion":
        ax.bar(x, [row["completed"] for row in rows], label="Completed", color=colors[0])
        ax.bar(x, [row["truncated"] for row in rows], bottom=[row["completed"] for row in rows],
               label="Cutoff", color=colors[1], hatch="//")
        ax.set(title="Self-play episode completion", ylabel="Game attempts")
        ax.legend(frameon=False, fontsize=8)
    elif name == "targets":
        bottom = [0] * len(rows)
        for key, label, color in zip(("target_win", "target_draw", "target_loss"),
                                      ("+1", "0", "-1"), (colors[2], "#bbbbbb", colors[1])):
            counts = [row[key] for row in rows]
            ax.bar(x, counts, bottom=bottom, label=label, color=color)
            bottom = [a + b for a, b in zip(bottom, counts)]
        ax.set(title="Actual self-play value targets", ylabel="Labelled positions")
        ax.legend(frameon=False, fontsize=8, ncol=3)
    elif name == "challenges":
        challenges = data["challenges"]
        names = [row["challenge"].replace("_", " ") for row in challenges]
        completed = [row["completed"] for row in challenges]
        ax.barh(names, completed, color=colors[0], label="Completed")
        ax.barh(names, [row["truncated"] for row in challenges], left=completed,
                color=colors[1], hatch="//", label="Cutoff")
        ax.set(title="Completion by training challenge", xlabel="Game attempts", ylabel="")
        ax.legend(frameon=False, fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
    elif name == "runtime":
        for key, label, color in zip(("self_play_seconds", "optimization_seconds", "validation_seconds"),
                                      ("Self-play", "Optimization", "Value development check" if data["configuration"].get("value_learning_enabled") else "Mate diagnostic"), colors):
            line(key, label, color, scale=1 / 60)
        ax.set(title="Measured phase time", ylabel="Minutes")
        ax.legend(frameon=False, fontsize=8)
    elif name == "fixed_policy":
        initial = data.get("initial_policy_validation")
        for key, label, color, split in (("fixed_train_ce", "Fixed training reference", colors[0], "training_reference"),
                                         ("fixed_validation_ce", "Reserved development validation", colors[1], "validation")):
            points = [(r["iteration"], r[key]) for r in rows if r.get(key) is not None]
            if initial:
                points.insert(0, (0, initial[split]["cross_entropy"]))
            if points:
                ax.plot(*zip(*points), marker="o", markersize=3, color=color, label=label)
        ax.set(title="Fixed teacher-imitation fit", ylabel="Cross-entropy (nats)")
        ax.legend(frameon=False, fontsize=8)
    elif name == "strength":
        for key, label, color in (("standard-parent", "Frozen parent", colors[0]),
                                   ("standard-heuristic", "Heuristic MCTS", colors[1])):
            points = [r for r in data.get("strength", []) if r["benchmark"] == key and r["challenge"] == "all"]
            if points:
                ax.errorbar([r["iteration"] for r in points], [r["score"] for r in points],
                    yerr=([r["score"]-r["lower"] for r in points], [r["upper"]-r["score"] for r in points]),
                    color=color, marker="o", capsize=3, label=label)
        ax.axhline(.5, color="#888888", linestyle="--", linewidth=.8)
        ax.set(title="Fixed standard-chess development matches", ylabel="Score / attempt (cutoffs = 0)", ylim=(-.03, 1.03))
        ax.legend(frameon=False, fontsize=8)
    elif name == "challenge_strength":
        names = sorted({r["challenge"] for r in data.get("strength", [])
                        if r["benchmark"] == "challenges-parent" and r["challenge"] != "all"})
        for challenge in names:
            points = [r for r in data["strength"] if r["benchmark"] == "challenges-parent" and r["challenge"] == challenge]
            ax.plot([r["iteration"] for r in points], [r["score"] for r in points], marker="o", markersize=3, label=challenge)
        ax.set(title="All-preset development matches vs frozen parent", ylabel="Score / attempt (cutoffs = 0)", ylim=(-.03, 1.03))
        ax.legend(frameon=False, fontsize=6, ncol=2)
    elif name == "evaluation":
        labels, bottom = [], [0] * len(data["evaluations"])
        for row in data["evaluations"]:
            labels.append(f"{row['report']}\n{row['opponent']} / {row['challenge']}")
        for key, label, color in zip(("wins", "draws", "losses", "truncated"),
                                      ("Win", "Draw", "Loss", "Cutoff"),
                                      (colors[2], "#bbbbbb", colors[1], "#9e85b8")):
            counts = [row[key] for row in data["evaluations"]]
            ax.barh(labels, counts, left=bottom, label=label, color=color)
            bottom = [a + b for a, b in zip(bottom, counts)]
        ax.set(title="External evaluation outcomes", xlabel="Games", ylabel="")
        ax.legend(frameon=False, fontsize=8, ncol=4)


def export_report(run: Path, output: Path, *, individual=True, evaluations=(), include_default_evaluation=True):
    data = load_run(run, evaluations, include_default_evaluation=include_default_evaluation)
    if data.get("run_type") == "five_challenge":
        raise ValueError("Export these figures with python -m chess_app.mcts_training.five_challenge_report --run RUN --output NEW_DIRECTORY")
    matplotlib = plotting_available()
    import matplotlib.pyplot as plt

    if not data["iterations"]:
        raise ValueError("No completed iteration reports available yet")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("iterations", data["iterations"]), ("episodes", data["episodes"]),
                       ("challenges", data["challenges"]), ("evaluations", data["evaluations"]),
                       ("checkpoint_scores", data.get("strength", []))):
        if rows:
            with (output / f"{name}.csv").open("x", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    with (output / "index.html").open("x", encoding="utf-8") as stream:
        stream.write(dashboard_html(data))
    with (output / "metrics.json").open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
    full_game = data["configuration"].get("profile") in FULL_GAME_PROFILES
    names = (["policy", "search_q", "parameter_change", "completion", "terminal_outcomes", "challenges"]
             if full_game else ["policy", "value", "mates", "completion", "targets", "challenges"])
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "none",
                         "pdf.fonttype": 42, "axes.titlesize": 10}):
        def save(figure, name):
            try:
                for extension in ("png", "svg", "pdf"):
                    with (output / f"{name}.{extension}").open("xb") as stream:
                        figure.savefig(stream, format=extension, dpi=300, bbox_inches="tight")
            finally:
                plt.close(figure)

        figure, axes = plt.subplots(3, 2, figsize=(12, 11), layout="constrained")
        for ax, name in zip(axes.flat, names):
            _draw_panel(ax, name, data)
        figure.suptitle(f"{data['run']} | evaluator: {data['value_evaluator']}", fontsize=12)
        save(figure, "overview")
        novelty_enabled = bool(data["configuration"].get("exploration", {}).get("novelty_weight"))
        signal_names = ((["terminal_return", "novelty_bonus", "challenge_failure_rate", "terminal_outcomes"] if novelty_enabled else
                         ["terminal_return", "challenge_failure_rate", "terminal_outcomes"]) if full_game else
                        ["terminal_return", "challenge_failure_rate", "subgoal_completion",
                         "shaping_return", "novelty_bonus", "terminal_outcomes"])
        if individual and data["configuration"].get("exploration"):
            plot_rows, plot_columns = ((2, 2) if novelty_enabled else (1, 3)) if full_game else (3, 2)
            figure, axes = plt.subplots(plot_rows, plot_columns,
                                       figsize=(12, 11 if not full_game else 8 if novelty_enabled else 4), layout="constrained")
            for ax, name in zip(axes.flat, signal_names):
                _draw_panel(ax, name, data)
            figure.suptitle(f"{data['run']} | " + ("full-game outcomes" if full_game else "task outcomes and separate guidance signals"), fontsize=12)
            save(figure, "reward_overview")
        if individual:
            extra = (["fixed_policy"] if data.get("initial_policy_validation") else [])
            extra += ["strength"] if data.get("strength") else []
            extra += (["challenge_strength"] if any(r["benchmark"].startswith("challenges-")
                       for r in data.get("strength", [])) else [])
            extra += ["rewards", "rm_rewards", "rm_transition_rewards", "rollouts"] if data["configuration"].get("exploration") and not full_game else []
            if full_game and data["configuration"].get("search", {}).get("rollout_policies"):
                extra += ["rollouts"]
            if full_game and novelty_enabled:
                extra += ["novelty_weight"]
            if data["configuration"].get("value_learning_enabled"):
                extra += ["value", "value_validation", "value_blend", "value_calibration"]
            extra += signal_names if data["configuration"].get("exploration") else []
            for name in dict.fromkeys(names + ["runtime"] + extra + (["evaluation"] if data["evaluations"] else [])):
                size = (7.2, max(3.4, .45 * len(data["evaluations"]))) if name == "evaluation" else (6.2, 4)
                figure, ax = plt.subplots(figsize=size, layout="constrained")
                _draw_panel(ax, name, data)
                save(figure, name)
        else:
            extra = ["rewards", "rm_rewards", "rm_transition_rewards", "rollouts"] if data["configuration"].get("exploration") else []
            for name in (["fixed_policy"] if data.get("initial_policy_validation") else []) + (["strength"] if data.get("strength") else []) + extra:
                figure, ax = plt.subplots(figsize=(6.2, 4), layout="constrained")
                _draw_panel(ax, name, data)
                save(figure, name)
    manifest = {"generated_utc": datetime.now(timezone.utc).isoformat(),
                "run": str(Path(run).resolve()), "matplotlib": matplotlib.__version__,
                "source_sha256": data["source_sha256"], "notes": data["notes"],
                "figure_style": "raw iteration means; no smoothing or invented uncertainty",
                "files": sorted(path.name for path in output.iterdir())}
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
    with (output / "CAPTIONS.md").open("x", encoding="utf-8") as stream:
        stream.write("# Figure interpretation\n\n" + "\n\n".join(data["notes"]) + "\n\n"
                     "Report training seed, source checkpoint, teacher replay, search budget, limits and compute devices "
                     "from metrics.json. Repeat experiments with independent training seeds before claiming reproducibility. "
                     "Use separate held-out matches for playing-strength claims; training loss is not chess strength.\n")
    return data


def dashboard_server(run: Path, port: int):
    run = Path(run).resolve()
    load_run(run)  # Fail before opening a listener if the run does not exist.

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                if self.path not in ("/", "/data.json"):
                    self.send_error(404)
                    return
                data = load_run(run)
                content = (json.dumps(data, allow_nan=False) if self.path == "/data.json"
                           else dashboard_html(data)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json" if self.path == "/data.json" else "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(content)
            except (OSError, ValueError, KeyError):
                self.send_error(503, "Training reports are being updated; retry shortly")

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve_dashboard(run: Path, port: int):
    with dashboard_server(run, port) as server:
        print(f"Training dashboard: http://127.0.0.1:{server.server_port} (read-only, refreshes every 15 seconds)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="New export directory; existing directories are refused")
    parser.add_argument("--evaluation", type=Path, action="append", default=[])
    parser.add_argument("--serve", action="store_true", help="Read-only local dashboard; needs no plotting dependencies")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    if args.serve:
        if args.output or args.evaluation:
            parser.error("--serve reads training reports only; use a separate export command for evaluation figures")
        serve_dashboard(args.run, args.port)
    else:
        if args.output is None:
            parser.error("export requires --output NEW_DIRECTORY")
        export_report(args.run, args.output, evaluations=args.evaluation)
        print(f"Figures and data: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
