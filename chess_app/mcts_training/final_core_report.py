"""Summarize the final agent's benchmark, policy training, and frozen-value audit."""

from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import random
import tempfile

from chess_app.mcts_training.core_stockfish_report import MODES
from chess_app.mcts_training.final_core_benchmark import read_json, scheduled_games


MODE_TITLES = {"candidate-only": "Only our agent constrained",
               "both-constrained": "Both players constrained", "standard": "Ordinary chess"}
OUTCOMES = (("win", "Win", "#27786e"), ("draw", "Draw", "#9bb3c7"), ("loss", "Loss", "#b94d47"),
            ("truncated", "Cutoff", "#e3c68b"), ("pending", "Pending", "#e3e7ea"))


def plotter():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_plot(plt, fig, path):
    for extension in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{extension}"), dpi=170)
    plt.close(fig)


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Totals:
    def __init__(self):
        self.counts = Counter()
        self.search = defaultdict(Counter)

    def observe(self, row):
        self.counts[row["outcome"]] += 1
        if row["outcome"] != "truncated":
            for role, field in (("candidate", "rm_rules_satisfied"), ("opponent", "opponent_rm_rules_satisfied")):
                failed = role in row.get("rule_losers", ())
                self.counts[f"{role}_rule_losses"] += failed
                self.counts[f"{role}_satisfied"] += bool(row.get(field)) and not failed
        for role, values in row["search_statistics"].items():
            self.search[role].update({name: values[name] for name in ("decisions", "seconds", "simulations")})

    def row(self, mode):
        counts = self.counts
        planned = counts["planned"]
        finished = sum(counts[k] for k in ("win", "draw", "loss"))
        points = counts["win"] + .5 * counts["draw"]
        result = {"planned": planned, "finished": finished,
                  **{k: counts[k] for k in ("win", "draw", "loss", "truncated")},
                  "pending": planned - finished - counts["truncated"],
                  "score_finished": points / finished if finished else None,
                  "score_min": points / planned, "score_max": (points + planned - finished) / planned}
        for role, constrained in (("candidate", mode != "standard"), ("opponent", mode == "both-constrained")):
            failures = counts[f"{role}_rule_losses"]
            satisfied = counts[f"{role}_satisfied"]
            result[f"{role}_rule_losses"] = failures if constrained else None
            result[f"{role}_rule_failure_rate"] = failures / finished if constrained and finished else None
            result[f"{role}_rules_satisfied_at_end"] = satisfied if constrained else None
            result[f"{role}_rules_satisfied_rate"] = satisfied / finished if constrained and finished else None
            cost = self.search[role]
            result[f"{role}_seconds_per_move"] = cost['seconds'] / cost['decisions'] if cost['decisions'] else None
            result[f"{role}_simulations_per_move"] = cost['simulations'] / cost['decisions'] if cost['decisions'] else None
        return result


def evaluation_tables(root, suite):
    split_totals, rule_totals = defaultdict(Totals), defaultdict(Totals)
    for mode in MODES:
        expected = {}
        for game_id, _, condition, _, rung, pair, color, seed, _ in scheduled_games(suite, mode):
            split = (mode, condition["split"], rung["label"])
            rule = (*split, condition["name"])
            expected[game_id] = (split_totals[split], rule_totals[rule], rule, pair, "white" if color else "black", seed)
            split_totals[split].counts["planned"] += 1
            rule_totals[rule].counts["planned"] += 1
        for path in sorted((root / "shards" / mode).glob("*/games/*.json")):
            row = read_json(path)
            if row["game_id"] not in expected:
                raise ValueError(f"Unexpected or duplicate game: {path}")
            split, rule, expected_rule, pair, color, seed = expected.pop(row["game_id"])
            if ((row["mode"], row["split"], row["opponent"], row["challenge"]) != expected_rule
                    or (row["pair"], row["color"], row["seed"]) != (pair, color, seed)):
                raise ValueError(f"Game differs from the frozen schedule: {path}")
            split.observe(row)
            rule.observe(row)
    return ([{"mode": mode, "split": split, "opponent": opponent, **total.row(mode)}
             for (mode, split, opponent), total in split_totals.items()],
            [{"mode": mode, "split": split, "opponent": opponent, "rule": rule, **total.row(mode)}
             for (mode, split, opponent, rule), total in rule_totals.items()])


def evaluation_report(root):
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    suite = read_json(root / "benchmark.json")
    scores, rules = evaluation_tables(root, suite)
    output = Path(tempfile.mkdtemp(prefix="eval-report-", dir=root))
    write_csv(output / "outcomes-by-split.csv", scores)
    write_csv(output / "outcomes-by-rule.csv", rules)
    plt = plotter()
    for mode in MODES:
        rows = [row for row in scores if row["mode"] == mode]
        splits = list(dict.fromkeys(row["split"] for row in rows))
        fig, axes = plt.subplots(1, len(splits), figsize=(4.8 * len(splits) + 1.5, 4.3), squeeze=False,
                                 sharex=True, layout="constrained")
        for axis, split in zip(axes[0], splits):
            group = [row for row in rows if row["split"] == split]
            left = [0.] * len(group)
            for outcome, _, color in OUTCOMES:
                width = [row[outcome] / row["planned"] for row in group]
                axis.barh(range(len(group)), width, left=left, color=color)
                left = [a + b for a, b in zip(left, width)]
            axis.set_yticks(range(len(group)), [row["opponent"] for row in group])
            axis.invert_yaxis()
            axis.set_xlim(0, 1)
            axis.set_title(split.capitalize())
            axis.set_xlabel("Share of planned games")
            axis.xaxis.set_major_formatter(PercentFormatter(1))
        fig.suptitle(MODE_TITLES[mode] + " · Final RL agent")
        handles = [Patch(facecolor=color, label=label) for _, label, color in OUTCOMES]
        fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)
        save_plot(plt, fig, output / f"{mode}-outcomes")

        if mode == "standard":
            continue
        fig, axes = plt.subplots(1, len(splits), figsize=(4.8 * len(splits) + 1.5, 4.3), squeeze=False,
                                 sharex=True, layout="constrained")
        for axis, split in zip(axes[0], splits):
            group = [row for row in rows if row["split"] == split]
            for index, row in enumerate(group):
                for role, symbol, color in (("candidate", "o", "#24786d"), ("opponent", "s", "#9d624a")):
                    rate = row[f"{role}_rule_failure_rate"]
                    if rate is not None:
                        axis.plot(rate, index + (.12 if role == "opponent" else -.12), marker=symbol, color=color)
            axis.set_yticks(range(len(group)), [row["opponent"] for row in group])
            axis.invert_yaxis()
            axis.set_xlim(-.025, 1.025)
            axis.set_title(split.capitalize())
            axis.set_xlabel("Rule failures / finished games")
            axis.xaxis.set_major_formatter(PercentFormatter(1))
            axis.grid(axis="x", color="#e3e7ea")
        fig.suptitle(MODE_TITLES[mode] + " · Rule adherence")
        handles = [Patch(facecolor="#24786d", label="Our agent")]
        if mode == "both-constrained":
            handles.append(Patch(facecolor="#9d624a", label="Opponent"))
        fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)
        save_plot(plt, fig, output / f"{mode}-adherence")
    (output / "README.md").write_text(
        "Scores award one point for a win and half a point for a draw. The score range in CSVs allows "
        "each cutoff or pending result to contribute anywhere from zero to one point. Rule-failure rates "
        "use finished games. Early termination by the other player can shorten rule exposure. "
        "Rule satisfaction at termination is also in the CSVs. Stockfish searches only ordinary chess "
        "below its current move. The rollout opponent uses a separate search budget.\n", encoding="utf-8")
    report_lines = ["# Final RL agent vs. the benchmark opponents", "",
                    "| Setup | Wins / draws / losses | Finished score | Rule losses | Cutoff / pending |",
                    "| --- | ---: | ---: | ---: | ---: |"]
    for mode in MODES:
        group = [row for row in scores if row["mode"] == mode and row["split"] in ("test", "standard")]
        totals = {key: sum(row[key] for row in group) for key in ("win", "draw", "loss", "finished", "truncated", "pending")}
        finished = totals["finished"]
        score = f"{(totals['win'] + .5 * totals['draw']) / finished:.1%}" if finished else "Pending"
        failures = str(sum(row["candidate_rule_losses"] for row in group)) if mode != "standard" else "—"
        report_lines.append(f"| {MODE_TITLES[mode]} | {totals['win']} / {totals['draw']} / {totals['loss']} | "
                            f"{score} | {failures} | {totals['truncated']} / {totals['pending']} |")
    report_lines.extend(["", "Challenge rows above use held-out test rules. Rule losses are for our agent. "
                         "Read the opponent and split breakdown in `outcomes-by-split.csv` and the charts. "
                         "The training and frozen-value figures explain the learning signals and value estimates separately."])
    (output / "HELD_OUT_RESULTS.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(output)


def sampled_completed(path, per_group=32):
    groups = defaultdict(list)
    seen = Counter()
    rng = random.Random(7331)
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            if row["outcome"] != "completed":
                continue
            group = "Ordinary" if row["grammar"] == "CHALLENGE()" else "Core challenges"
            pool = groups[group]
            seen[group] += 1
            slot = rng.randrange(seen[group])
            if len(pool) < per_group:
                pool.append((index, row))
            elif slot < per_group:
                pool[slot] = (index, row)
    return groups


def training_report(root):
    from chess_app.mcts_training.core_value_audit import position_rows, report
    from chess_app.mcts_training.frozen_nnue import FrozenNNUEEvaluator

    suite = read_json(root / "benchmark.json")
    training = root / "training"
    output = Path(tempfile.mkdtemp(prefix="training-report-", dir=root))
    with (training / "history.csv").open(encoding="utf-8", newline="") as stream:
        history = list(csv.DictReader(stream))
    if not history:
        raise ValueError("No training history to plot")
    plt = plotter()
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    hours = [float(row["elapsed_seconds"]) / 3600 for row in history]
    panels = (("completed", "Completed self-play games"),
              ("active_terminal_policy_observations", "Active outcome samples per round"),
              ("terminal_policy_loss", "Terminal policy loss per round"),
              ("reserved_teacher_policy_kl", "Reserved teacher KL"))
    for axis, (key, title) in zip(axes.flat, panels):
        axis.plot(hours, [float(row[key]) for row in history], color="#27786e")
        axis.set_title(title)
        axis.set_xlabel("Active training hours")
        axis.grid(alpha=.18)
    fig.suptitle("Outcome-driven policy training with frozen NNUE")
    save_plot(plt, fig, output / "policy-training")

    evaluator = FrozenNNUEEvaluator(None, Path(suite["plan"]["options"]["nnue"]))
    values = []
    for group, games in sampled_completed(training / "experience.jsonl").items():
        for game_id, game in games:
            batch = position_rows(game, source=group, game_id=game_id, evaluator=evaluator, positions=8)
            for row in batch:
                row["search_value"] = game["trace"][row["ply"]].get("root_search_value")
            values.extend(batch)
    if not values:
        raise ValueError("No completed training games for the frozen value audit")
    write_csv(output / "value-positions.csv", values)
    (output / "value-audit.json").write_text(json.dumps(report(values), indent=2), encoding="utf-8")
    groups = sorted({row["source"] for row in values})
    fig, axes = plt.subplots(1, len(groups), figsize=(5.1 * len(groups), 4.4), squeeze=False, layout="constrained")
    for axis, group in zip(axes[0], groups):
        for key, label, color in (("nnue_value", "Frozen NNUE", "#27786e"),
                                  ("search_value", "MCTS estimate", "#476998")):
            bins = defaultdict(list)
            for row in values:
                predicted = row[key]
                if row["source"] == group and predicted is not None and math.isfinite(predicted):
                    bins[min(7, int((predicted + 1) * 4))].append((predicted, row["target"]))
            means = [(sum(x for x, _ in entries) / len(entries), sum(y for _, y in entries) / len(entries))
                     for _, entries in sorted(bins.items())]
            if means:
                axis.plot(*zip(*means), marker="o", label=label, color=color)
        axis.plot([-1, 1], [-1, 1], linestyle=":", color="#a1aab1")
        axis.set(xlim=(-1, 1), ylim=(-1, 1), xlabel="Mean predicted value", ylabel="Mean eventual result", title=group)
        axis.legend(frameon=False)
    fig.suptitle("Value estimates vs. observed self-play outcomes")
    save_plot(plt, fig, output / "value-calibration")
    (output / "README.md").write_text(
        "The RL run trained the policy and held NNUE fixed, so it has no learned value loss curve. "
        "The value plot compares estimates with eventual results from up to 32 sampled completed games "
        "per group, at eight positions per game. It measures calibration under the recorded play. "
        "The training sample counts may include repeated optimizer observations.\n", encoding="utf-8")
    print(output)
