"""Aggregate independent continuation seeds with honest sample-SD bands."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics

from chess_app.mcts.reporting import load_run, plotting_available


def aggregate_runs(paths):
    runs = [load_run(Path(path)) for path in paths]
    if len(runs) < 2:
        raise ValueError("seed aggregation requires at least two independent training seeds")
    seeds, protocol = set(), None
    streams, sources = [], {}
    for run in runs:
        config = run["configuration"]
        args = config.get("arguments", {})
        seed = args.get("seed")
        if not isinstance(seed, int) or seed in seeds:
            raise ValueError("each run needs a distinct recorded integer training seed")
        seeds.add(seed)
        validation = config.get("fixed_policy_validation") or {}
        if not config.get("parent_checkpoint_sha256") or not validation.get("corpus_sha256"):
            raise ValueError("seed comparison needs parent and fixed-validation corpus hashes")
        if config.get("teacher_replay_samples", 0) and not config.get("teacher_replay_sha256"):
            raise ValueError("seed comparison needs a training teacher-corpus hash")
        ignore = {"seed", "output", "resume", "suite", "teacher_replay", "policy_validation"}
        current = {"parent": config["parent_checkpoint_sha256"], "corpus": validation["corpus_sha256"],
                   "suite": config.get("suite_sha256"), "search": config.get("search"),
                   "training_teacher": config.get("teacher_replay_sha256"),
                   "value_evaluator": config.get("value_evaluator"), "code_revision": config.get("code_revision"),
                   "torch": config.get("torch"), "devices": config.get("devices"),
                   "hyperparameters": {key: value for key, value in args.items() if key not in ignore},
                   "benchmark": config.get("checkpoint_benchmark")}
        if protocol is not None and current != protocol:
            raise ValueError("runs differ in parent, data, code, hyperparameters or benchmark protocol")
        protocol = current
        points = {}
        initial = run.get("initial_policy_validation")
        if initial:
            for split, key in (("training_reference", "fixed_train_ce"), ("validation", "fixed_validation_ce")):
                points[(key, 0)] = initial[split]["cross_entropy"]
        for row in run["iterations"]:
            for key in ("fixed_train_ce", "fixed_validation_ce", "fixed_train_kl", "fixed_validation_kl"):
                if row.get(key) is not None:
                    points[(key, row["iteration"])] = row[key]
        for row in run.get("strength", []):
            points[(f"{row['benchmark']}/{row['challenge']}", row["iteration"])] = row["score"]
        streams.append((seed, points))
        sources.update(run["source_sha256"])
    # No interpolation, forward filling, or changing seed count along a curve.
    common = set.intersection(*(set(points) for _, points in streams))
    if not common:
        raise ValueError("runs have no common measured checkpoints")
    summary, raw = [], []
    for series, iteration in sorted(common):
        values = [points[(series, iteration)] for _, points in streams]
        summary.append({"series": series, "iteration": iteration, "seeds": len(values),
                        "mean": statistics.mean(values), "sample_sd": statistics.stdev(values)})
        raw.extend({"seed": seed, "series": series, "iteration": iteration, "value": points[(series, iteration)]}
                   for seed, points in streams)
    return {"seeds": sorted(seeds), "protocol": protocol, "curves": summary, "seed_curves": raw,
            "source_sha256": sources,
            "scope": "Independent continuations of the same trained parent, not independent training from scratch.",
            "band": "Mean plus/minus one sample SD across training seeds; clipped to score bounds; not a confidence interval.",
            "alignment": "Only exact measured checkpoints present in every run; no imputation or smoothing."}


def export_seed_report(paths, output):
    data = aggregate_runs(paths)
    plotting_available()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name in ("curves", "seed_curves"):
        with (output / f"{name}.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[name][0]))
            writer.writeheader()
            writer.writerows(data[name])
    with (output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "none", "pdf.fonttype": 42}):
        def curve(ax, series, label, color, bounded=False):
            rows = [row for row in data["curves"] if row["series"] == series]
            if not rows:
                return
            iterations = [row["iteration"] for row in rows]
            for seed in data["seeds"]:
                points = [row for row in data["seed_curves"] if row["series"] == series and row["seed"] == seed]
                ax.plot([r["iteration"] for r in points], [r["value"] for r in points], color=color, alpha=.25, linewidth=.7)
            means = [r["mean"] for r in rows]
            lower = [max(0, r["mean"] - r["sample_sd"]) for r in rows]
            upper = [min(1, r["mean"] + r["sample_sd"]) if bounded else r["mean"] + r["sample_sd"] for r in rows]
            ax.fill_between(iterations, lower, upper, color=color, alpha=.15)
            ax.plot(iterations, means, color=color, marker="o", markersize=3, label=label)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.2)
            ax.set_xlabel("Training iteration")

        figure, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
        curve(axes[0], "fixed_train_ce", "Fixed train reference", "#2166ac")
        curve(axes[0], "fixed_validation_ce", "Reserved development validation", "#df734d")
        axes[0].set(title="Fixed teacher-imitation fit", ylabel="Cross-entropy (nats)")
        for series, label, color in (("standard-parent/all", "Frozen parent", "#2166ac"),
                                      ("standard-heuristic/all", "Heuristic MCTS", "#df734d")):
            curve(axes[1], series, label, color, bounded=True)
        axes[1].set(title="Fixed development match scores", ylabel="Score / attempt (cutoffs = 0)", ylim=(-.03, 1.03))
        for ax in axes:
            if ax.get_legend_handles_labels()[0]:
                ax.legend(frameon=False, fontsize=8)
        figure.suptitle(f"{len(data['seeds'])} continuation seeds | mean ± 1 sample SD (not CI)")
        try:
            for extension in ("png", "svg", "pdf"):
                with (output / f"seed_comparison.{extension}").open("xb") as stream:
                    figure.savefig(stream, format=extension, dpi=300, bbox_inches="tight")
        finally:
            plt.close(figure)
        challenges = sorted({row["series"].split("/", 1)[1] for row in data["curves"]
                             if row["series"].startswith("challenges-parent/") and not row["series"].endswith("/all")})
        if challenges:
            columns = 3
            height = (len(challenges) + columns - 1) // columns
            figure, axes = plt.subplots(height, columns, figsize=(12, 3 * height),
                                        layout="constrained", squeeze=False)
            for ax, challenge in zip(axes.flat, challenges):
                curve(ax, f"challenges-parent/{challenge}", challenge, "#2166ac", bounded=True)
                ax.set(title=challenge.replace("_", " "), ylabel="Score / attempt", ylim=(-.03, 1.03))
            for ax in list(axes.flat)[len(challenges):]:
                ax.set_visible(False)
            figure.suptitle("All-preset matches vs frozen parent | mean ± 1 sample SD across seeds")
            try:
                for extension in ("png", "svg", "pdf"):
                    with (output / f"challenge_seed_comparison.{extension}").open("xb") as stream:
                        figure.savefig(stream, format=extension, dpi=300, bbox_inches="tight")
            finally:
                plt.close(figure)
    with (output / "CAPTIONS.md").open("x", encoding="utf-8") as stream:
        stream.write("\n\n".join((data["scope"], data["band"], data["alignment"],
            "Thin lines show individual seeds. These development curves are not a blind test or an Elo estimate. "
            "Three seeds can reveal variability but do not establish a precise uncertainty estimate.")) + "\n")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    export_seed_report(args.run, args.output)
    print(f"Across-seed figures: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
