"""Live counts and final figures for each Core Stockfish match setup."""

from collections import Counter, defaultdict
import csv


OUTCOMES = ("win", "draw", "loss", "truncated")
MODES = ("candidate-only", "both-constrained", "standard")


def counts(rows, planned):
    outcomes = Counter(row["outcome"] for row in rows)
    losses = Counter(role for row in rows for role in row.get("rule_losers", ()))
    completed = sum(outcomes[key] for key in OUTCOMES[:3])
    points = outcomes["win"] + .5 * outcomes["draw"]
    return {"planned": planned, **{key: outcomes[key] for key in OUTCOMES},
            "pending": planned - len(rows), "completed": completed,
            "score": points / completed if completed else None,
            "candidate_rule_losses": losses["candidate"], "opponent_rule_losses": losses["opponent"]}


def progress(plan, records, status, workers):
    rule_counts = Counter(row["split"] for row in plan["conditions"])
    grouped = defaultdict(list)
    for row in records:
        grouped[row["split"], row["opponent"], row["candidate"]].append(row)
    planned_counts = plan.get("planned_by_rung", {})
    by_rung = [{"split": split, "opponent": rung["label"], "candidate": candidate["label"],
                **counts(grouped[split, rung["label"], candidate["label"]],
                         planned_counts.get(split, {}).get(rung["label"], 0) if planned_counts else 2 * plan["pairs"] * n)}
               for split, n in rule_counts.items() for rung in plan["rungs"] for candidate in plan["candidates"]]
    planned = sum(cell["planned"] for cell in by_rung)
    return {"mode": plan["mode"], "policy_only": plan.get("policy_only", False),
            "status": status, "workers": workers, "rules_by_split": dict(rule_counts),
            "recorded": len(records), **counts(records, planned), "cells": by_rung}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(plan, records, output):
    import json

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    from chess_app.mcts_training.full_game import pgn_text

    records = sorted(records, key=lambda row: row["game_id"])
    with (output / "games.jsonl").open("w", encoding="utf-8") as stream, \
            (output / "games.pgn").open("w", encoding="utf-8") as pgn:
        for row in records:
            stream.write(json.dumps(row) + "\n")
            pgn.write(pgn_text(row, event=f"Core Stockfish {plan['mode']} ({row['candidate']} vs {row['opponent']})"))
    cells = progress(plan, records, "complete", 0)["cells"]
    write_csv(output / "scores-by-split.csv", cells)
    by_rule = defaultdict(list)
    for row in records:
        by_rule[row["split"], row["challenge"], row["opponent"], row["candidate"]].append(row)
    write_csv(output / "scores-by-rule.csv",
              [{"split": split, "challenge": rule, "opponent": rung, "candidate": model,
                **counts(rows, 2 * plan["pairs"])} for (split, rule, rung, model), rows in by_rule.items()])

    titles = {"candidate-only": "Only our agent constrained", "both-constrained": "Both players constrained",
              "standard": "Ordinary chess"}
    palette = {"win": "#247a73", "draw": "#a4b9cb", "loss": "#bd534c", "truncated": "#ead2a1"}
    splits = list(dict.fromkeys(cell["split"] for cell in cells))
    figure, axes = plt.subplots(len(splits), 1, figsize=(9, 3.2 * len(splits) + 1.25), squeeze=False)
    title = "Only our agent constrained · Rule value adjustment off" if plan.get("policy_only") else titles[plan["mode"]]
    figure.suptitle(title, fontsize=17, fontweight="bold", y=.97)
    figure.text(.5, .925 if len(splits) > 1 else .88,
                "Left hatched bar: initial checkpoint     •     Right solid bar: trained checkpoint",
                ha="center", color="#3d5161", fontsize=10)
    for split, axis in zip(splits, axes[:, 0]):
        rows = [cell for cell in cells if cell["split"] == split]
        rung_labels = [rung["label"] for rung in plan["rungs"]]
        axis.set_title(f"{split.capitalize()}  ·  {rows[0]['planned']} games per checkpoint and rung",
                       loc="left", fontsize=10, fontweight="bold", pad=8)
        axis.set_ylim(0, 1)
        axis.set_xlim(-.55, len(rung_labels) - .45)
        axis.set_xticks(range(len(rung_labels)), rung_labels)
        axis.set_yticks([0, .5, 1])
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e4e9ee")
        axis.tick_params(length=0, pad=5)
        for spine in axis.spines.values():
            spine.set_visible(False)
        for index, row in enumerate(rows):
            x = index // 2 + (-.19 if row["candidate"] == "Initial" else .19)
            bottom = 0.
            for outcome, color in palette.items():
                height = row[outcome] / row["planned"]
                axis.bar(x, height, width=.34, bottom=bottom, color=color, edgecolor="white", linewidth=.5,
                         hatch="///" if row["candidate"] == "Initial" else None)
                bottom += height
    figure.legend([Patch(facecolor=color) for color in palette.values()], ["Win", "Draw", "Loss", "Cutoff"],
                  loc="lower center", bbox_to_anchor=(.5, .065), ncol=4, frameon=False)
    figure.text(.5, .05, "Stockfish settings · Min / % is the chance of taking its move at minimum UCI Elo",
                ha="center", fontsize=8, color="#3d5161")
    figure.subplots_adjust(left=.09, right=.98, top=.86 if len(splits) > 1 else .78,
                           bottom=.15 if len(splits) > 1 else .23, hspace=.50)
    for extension in ("png", "pdf"):
        figure.savefig(output / f"outcomes.{extension}", dpi=180)
    plt.close(figure)
