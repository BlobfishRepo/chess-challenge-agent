"""Build reviewable deliverables for the natural-language adaptation experiment."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path


UPDATES = (0, 100, 200, 300)
ARMS = ("adaptation", "control")
DATASETS = ("core-nlp", "DS000009", "DS000010")
NAMES = {"core-nlp": "Core NLP", "DS000009": "Generic Core", "DS000010": "Expanded Synthesis"}
SIZES = {"core-nlp": 60, "DS000009": 67, "DS000010": 114}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def selected(evaluations):
    return max(UPDATES, key=lambda update: (
        evaluations[update]["metrics"]["core-nlp"]["canonical_match_rate"],
        evaluations[update]["metrics"]["core-nlp"]["status_accuracy"],
        -evaluations[update]["pooled_teacher_forced_loss"]))


def category(text, reference):
    value = (text + " " + reference).casefold()
    categories = []
    patterns = {
        "actor and ownership": ("actor(", "owner(", "your ", "opponent"),
        "moving versus captured piece": ("captured", "moved_piece", "captured_piece"),
        "logic and negation": ("forbid(", "not(", "unless", "never", "must not"),
        "temporal rules and deadlines": ("within(", "before(", "at_end(", "first ", "deadline"),
        "history references": ("previous_", "last move", "previous move", "earlier"),
        "quantifiers": ("each_block", "all ", "every ", "at least"),
        "board-state versus move-event predicates": ("board", "check", "from(", "to("),
        "compound requirements": ("and(", "or(", "sequence(", " and "),
    }
    for name, needles in patterns.items():
        if any(needle in value for needle in needles):
            categories.append(name)
    return "; ".join(categories) or "uncategorized"


def main(run_root=Path("runs/natural-language-adaptation-v1"),
         output=Path("docs/nlp/natural-language-adaptation")):
    output.mkdir(parents=True, exist_ok=True)
    evaluations = {arm: {u: load_json(run_root / arm / f"evaluation-{u:03d}.json") for u in UPDATES}
                   for arm in ARMS}
    exposures = {arm: load_json(run_root / arm / "sampling-exposure.json") for arm in ARMS}
    configurations = {arm: load_json(run_root / arm / "configuration.json") for arm in ARMS}
    summaries = {arm: load_json(run_root / arm / "training-summary-300.json")
                 for arm in ARMS}
    chosen = {arm: selected(evaluations[arm]) for arm in ARMS}
    chosen_trained = {arm: max(UPDATES[1:], key=lambda update: (
        evaluations[arm][update]["metrics"]["core-nlp"]["canonical_match_rate"],
        evaluations[arm][update]["metrics"]["core-nlp"]["status_accuracy"],
        -evaluations[arm][update]["pooled_teacher_forced_loss"])) for arm in ARMS}

    metric_fields = ("canonical_match_rate", "status_accuracy", "invalid_outputs",
                     "executable_rate_on_supported", "incomplete_rate", "truncation_rate",
                     "target_macro_canonical_match_rate", "teacher_forced_loss")
    with (output / "checkpoint-comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("arm", "update", "selected", "population",
            "canonical_exact_matches", *metric_fields, "pooled_teacher_forced_loss", "runtime_seconds"))
        writer.writeheader()
        for arm in ARMS:
            for update in UPDATES:
                evaluation = evaluations[arm][update]
                for dataset in DATASETS:
                    metrics = evaluation["metrics"][dataset]
                    writer.writerow({"arm": arm, "update": update, "selected": update == chosen[arm],
                        "population": NAMES[dataset], "canonical_exact_matches": round(
                            metrics["canonical_match_rate"] * SIZES[dataset]),
                        **{key: metrics[key] for key in metric_fields},
                        "pooled_teacher_forced_loss": evaluation["pooled_teacher_forced_loss"],
                        "runtime_seconds": evaluation["runtime_seconds"]})

    membership = configurations["adaptation"]["dataset_composition"]["validation_membership"]
    dataset_for_id = {example_id: dataset for dataset, ids in membership.items() for example_id in ids}
    all_details = {(arm, update): {row["example_id"]: row for row in evaluations[arm][update]["details"]}
                   for arm in ARMS for update in UPDATES}
    base = all_details[("adaptation", 0)]
    fields = ("example_id", "population", "text", "reference", "automated_categories",
              "baseline_prediction", "baseline_correct", "adaptation_selected_update",
              "adaptation_prediction", "adaptation_correct", "control_selected_update",
              "control_prediction", "control_correct", "adaptation_transition", "control_transition")
    rows = []
    def prediction_value(detail):
        prediction = detail.get("prediction") or {}
        return (prediction.get("rules") or [prediction.get("status") or detail.get("error") or "ERROR"])[0]
    for example_id in sorted(base):
        row = base[example_id]
        a = all_details[("adaptation", chosen_trained["adaptation"])][example_id]
        c = all_details[("control", chosen_trained["control"])][example_id]
        def transition(now):
            before, after = row["canonical_match"], now["canonical_match"]
            return "corrected" if not before and after else "regressed" if before and not after else "persistently-correct" if before else "persistent-failure"
        rows.append({"example_id": example_id, "population": NAMES[dataset_for_id[example_id]],
            "text": row["text"], "reference": row["expected"]["rules"][0],
            "automated_categories": category(row["text"], row["expected"]["rules"][0]),
            "baseline_prediction": prediction_value(row),
            "baseline_correct": row["canonical_match"], "adaptation_selected_update": chosen_trained["adaptation"],
            "adaptation_prediction": prediction_value(a),
            "adaptation_correct": a["canonical_match"], "control_selected_update": chosen_trained["control"],
            "control_prediction": prediction_value(c),
            "control_correct": c["canonical_match"], "adaptation_transition": transition(a),
            "control_transition": transition(c)})
    with (output / "prediction-comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)

    aggregates = {}
    for arm in ARMS:
        aggregates[arm] = {str(update): evaluations[arm][update]["metrics"] for update in UPDATES}
    summary = {"experiment": "natural-language-adaptation-v1", "checkpoint_verified_epoch": 20,
        "test_evaluated": False, "evaluation_updates": list(UPDATES), "selected_updates": chosen,
        "selected_trained_updates": chosen_trained,
        "configurations": {arm: {key: configurations[arm][key] for key in (
            "initial_checkpoint", "seed", "optimizer", "fresh_optimizer", "learning_rate",
            "learning_rate_schedule", "updates", "batch_size", "sampling", "dataset_probabilities",
            "validation_decoding", "device")} for arm in ARMS},
        "aggregate_metrics": aggregates, "sampling": exposures,
        "training_loss_mean": {arm: summaries[arm]["training_loss_mean"] for arm in ARMS}}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def score_line(arm, update):
        values = evaluations[arm][update]["metrics"]
        return " | ".join(f"{round(values[d]['canonical_match_rate']*SIZES[d])}/{SIZES[d]}" for d in DATASETS)
    report = f"""# Short natural-language adaptation

**Decision: stop this schedule.** Adaptation peaked at the Core NLP baseline of 11/60, below the 14/60 target. Its two-example lead over control at update 100 suggests less forgetting in this single-seed run. Both arms gained exact matches on Generic Core and Expanded Synthesis.

| Arm/checkpoint | Core NLP | Generic Core | Expanded Synthesis |
|---|---:|---:|---:|
| Baseline (update 0) | {score_line('adaptation', 0)} |
| Adaptation update 100 | {score_line('adaptation', 100)} |
| Control update 100 | {score_line('control', 100)} |
| Adaptation update 200 | {score_line('adaptation', 200)} |
| Control update 200 | {score_line('control', 200)} |
| Adaptation update 300 | {score_line('adaptation', 300)} |
| Control update 300 | {score_line('control', 300)} |

Core NLP exact match, then status accuracy, then pooled token loss select update 0 for both arms. Among trained checkpoints, both select update 100.

## Method

Both arms independently loaded `runs/expanded-synthesis-base-native-30ep-v1/best`, whose metadata identifies epoch 20. Model parameters and the native tokenizer were loaded without reinitialization; each arm created a fresh AdamW optimizer. Both used seed 20261204, batch size 4, 300 updates, constant learning rate 0.00005, gradient-norm clipping at 1.0, CUDA, and constrained greedy validation at updates 0/100/200/300.

Registry composition and existing holdout enforcement produced exactly 599 DS000009 and 1,030 DS000010 training examples, with validation memberships of 67 Generic Core, 114 Expanded Synthesis, and 60 Core NLP. No test population was loaded or evaluated. Target-balanced sampling first selected a dataset, then a canonical target uniformly within it, then one eligible wording uniformly.

Adaptation used 80% Generic Core. Control used the original 36.77% share. Generic Core draws included synthetic examples, so the mixture change only partially isolates natural wording. The adaptation arm resumed from saved update-200 state after a reporting failure.

Adaptation drew 953 Generic Core examples and 247 Expanded Synthesis examples across 1,200 exposures. Control drew 457 and 743, respectively. The paired predictions document corrections and regressions at the selected trained checkpoints.

See the [checkpoint metrics](checkpoint-comparison.csv), [paired predictions](prediction-comparison.csv), and [machine-readable summary](summary.json). The full exposure counts and provenance breakdown are in the summary. Per-update loss histories are in the training run artifacts.

## Reproducible PowerShell commands

```powershell
.\\.venv\\Scripts\\python.exe -m scripts.nlp_adaptation_experiment run-arm --arm adaptation --output runs\\natural-language-adaptation-v1\\adaptation
.\\.venv\\Scripts\\python.exe -m scripts.nlp_adaptation_experiment run-arm --arm control --output runs\\natural-language-adaptation-v1\\control
.\\.venv\\Scripts\\python.exe -m scripts.nlp_adaptation_experiment run-arm --arm adaptation --output runs\\natural-language-adaptation-v1\\adaptation --resume
.\\.venv\\Scripts\\python.exe -m scripts.nlp_adaptation_experiment run-arm --arm control --output runs\\natural-language-adaptation-v1\\control --resume
.\\.venv\\Scripts\\python.exe -m scripts.build_nlp_adaptation_report
.\\.venv\\Scripts\\python.exe -m pytest tests\\test_nlp_adaptation_experiment.py tests\\test_nlp_training.py -q
```

Evaluation runs as part of training. The report builder reads the saved evaluations.
"""
    (output / "REPORT.md").write_text(report, encoding="utf-8")

    sampling = ["# Sampling analysis", "", "Configured mixtures: adaptation 80%/20%; control 599/1629 (36.77%)/1030/1629 (63.23%).", ""]
    for arm in ARMS:
        x = exposures[arm]
        sampling += [f"## {arm.title()}", "", f"- Total wording exposures: {x['total_wording_exposures']}",
            f"- Realized dataset exposures: {x['dataset_exposures']}",
            f"- Unique canonical dataset-target pairs: {x['unique_targets']}",
            f"- Unique examples: {x['unique_examples']}", f"- Provenance exposures: {x['provenance_exposures']}", ""]
    sampling += ["Counts include repetitions. The provenance record demonstrates that Generic Core includes deterministic synthetic, agent-annotation, human-annotation, external unverified paraphrase, and developer-seed sources; it is not an all-human natural-language population."]

    transitions = Counter((row["population"], row["adaptation_transition"], row["control_transition"]) for row in rows)
    categories = defaultdict(Counter)
    for row in rows:
        for cat in row["automated_categories"].split("; "):
            categories[cat][row["adaptation_transition"]] += 1
    error = ["# Error analysis", "", f"Transition comparisons use the policy-selected trained checkpoints: adaptation {chosen_trained['adaptation']}, control {chosen_trained['control']}. Including update zero in selection chooses baseline for both arms, which would make transition analysis vacuous.", "",
             "## Correctness transitions", "", "| Population | Adaptation transition | Control transition | Count |", "|---|---|---|---:|"]
    error += [f"| {p} | {a} | {c} | {n} |" for (p, a, c), n in sorted(transitions.items())]
    error += ["", "## Automated structural categories", "", "These are lexical/structural tags, kept distinct from verified semantic interpretation.", "", "| Category | Corrected | Regressed | Persistent failures |", "|---|---:|---:|---:|"]
    error += [f"| {cat} | {counts['corrected']} | {counts['regressed']} | {counts['persistent-failure']} |" for cat, counts in sorted(categories.items())]
    error += ["", "The paired row-level predictions in `prediction-comparison.csv` identify every corrected, regressed, shared, unique, and persistent case. The experiment did not include an independently validated natural-wording or unseen-subtree label, so apparent category changes must not be interpreted as verified semantic recovery."]

    dynamics = ["# Training dynamics", "", "| Arm | Update | Mean training loss through update | Pooled validation token loss | Evaluation seconds |", "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        hist = summaries[arm]["history"]
        for update in UPDATES:
            mean = "n/a" if update == 0 else f"{sum(x['loss'] for x in hist[:update])/update:.6f}"
            e = evaluations[arm][update]
            dynamics.append(f"| {arm} | {update} | {mean} | {e['pooled_teacher_forced_loss']:.6f} | {e['runtime_seconds']:.1f} |")
    dynamics += ["", "Validation loss increased in both arms despite improvements on the two training-distribution validation populations. Core NLP exact match did not improve beyond baseline. Each scheduled trained checkpoint includes model/tokenizer files; `training-state.pt` contains the latest optimizer and RNG state for exact continuation from the last completed scheduled update."]
    with (output / "REPORT.md").open("a", encoding="utf-8") as stream:
        for section in (sampling, error, dynamics):
            stream.write("\n" + "\n".join(section).replace("# ", "## ", 1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
