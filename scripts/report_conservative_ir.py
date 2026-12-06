"""Summarize completed matched pilot evaluations, including partial runs."""

import csv
import json
from pathlib import Path

from chess_app.nlp.grounding_ir import encode
from scripts.build_nlp_adaptation_report import category


def main():
    root = Path("runs/conservative-ir-pilot")
    output = Path("docs/nlp/conservative-ir-pilot")
    output.mkdir(parents=True, exist_ok=True)
    checkpoints, predictions, dynamics = [], [], []
    configs, paired = {}, {}
    arms = ("grammar", "conservative-ir")
    for arm in arms:
        folder = root / arm
        config_path = folder / "configuration.json"
        if not config_path.exists():
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        configs[arm] = config
        membership = config["validation_membership"]
        for path in sorted(folder.glob("epoch-*.json")):
            artifact = json.loads(path.read_text(encoding="utf-8"))
            training = artifact["training"]
            epoch = training["epoch"]
            dynamics.append(dict(arm=arm, epoch=epoch, training_loss=training["training_loss"],
                                 validation_loss=training["validation_loss"], optimizer_updates=epoch * 408))
            report = artifact["validation_report"]
            if report is None:
                continue
            indexed = {detail["example_id"]: detail for detail in report["details"]}
            raw = artifact["raw_generations"]
            for population, ids in membership.items():
                details = [indexed[key] for key in ids]
                generations = [raw[d["text"]] for d in details]
                by_target = {}
                for detail in details:
                    target = detail["expected"]
                    key = (target["status"], tuple(target["rules"]))
                    by_target.setdefault(key, []).append(detail["canonical_match"])
                metrics = report["per_dataset"][population]
                checkpoints.append(dict(arm=arm, epoch=epoch, population=population,
                    exact_matches=sum(d["canonical_match"] for d in details), examples=len(details),
                    status_accuracy=metrics["status_accuracy"],
                    executability=metrics["executable_rate_on_supported"],
                    incomplete_rate=sum(not g["finished"] for g in generations) / len(ids),
                    valid_output_rate=sum(g["translation"] is not None for g in generations) / len(ids),
                    target_macro_exact=sum(sum(group) / len(group) for group in by_target.values()) / len(by_target)))
                for detail, generation in zip(details, generations):
                    paired.setdefault((epoch, population, detail["example_id"]), {})[arm] = detail, generation
    for (epoch, population, key), pair in sorted(paired.items()):
        if len(pair) != 2:
            continue
        grammar, grammar_raw = pair["grammar"]
        ir, ir_raw = pair["conservative-ir"]
        reference = next(iter(grammar["expected"]["rules"]), "")
        before, after = grammar["canonical_match"], ir["canonical_match"]
        transition = ("both-correct" if after else "regressed") if before else ("recovered" if after else "both-wrong")
        predictions.append(dict(epoch=epoch, population=population, example_id=key, text=grammar["text"],
            reference=reference, reference_ir=encode(reference) if reference else "",
            grammar_raw=grammar_raw["raw_generation"], ir_raw=ir_raw["raw_generation"],
            compiled_ir=next(iter((ir.get("prediction") or {}).get("rules", [])), ""),
            transition=transition, category=category(grammar["text"], reference)))
    for filename, rows, fields in [
        ("checkpoint-comparison.csv", checkpoints, ["arm", "epoch", "population", "exact_matches",
            "examples", "status_accuracy", "executability", "incomplete_rate", "valid_output_rate",
            "target_macro_exact"]),
        ("prediction-comparison.csv", predictions, ["epoch", "population", "example_id", "text",
            "reference", "reference_ir", "grammar_raw", "ir_raw", "compiled_ir", "transition", "category"]),
    ]:
        with (output / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else fields)
            writer.writeheader()
            writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(dict(configurations=configs,
        checkpoints=checkpoints, training=dynamics, paired_rows=len(predictions)), indent=2) + "\n", encoding="utf-8")
    lines = ["# Error analysis", "", "Structural tags are heuristic.",
             "", "| Epoch | Population | Recovered | Regressed | Both wrong |",
             "|---|---|---:|---:|---:|"]
    for epoch, population in sorted({(r["epoch"], r["population"]) for r in predictions}):
        group = [r["transition"] for r in predictions if (r["epoch"], r["population"]) == (epoch, population)]
        lines.append(f"| {epoch} | {population} | {group.count('recovered')} | {group.count('regressed')} | {group.count('both-wrong')} |")
    if not predictions:
        lines += ["", "Matched predictions are pending."]
    analysis = "\n".join(lines).replace("# Error analysis", "## Error analysis", 1)
    report_path = output / "REPORT.md"
    if report_path.exists():
        report_text = report_path.read_text(encoding="utf-8")
        start = "<!-- results:start -->"
        end = "<!-- results:end -->"
        if start in report_text and end in report_text:
            before, _, remainder = report_text.partition(start)
            _, _, after = remainder.partition(end)
            results = ["", "| Epoch | Population | Grammar | Conservative IR |",
                       "|---|---|---:|---:|"]
            indexed = {(r["epoch"], r["population"], r["arm"]): r for r in checkpoints}
            for epoch, population in sorted({key[:2] for key in indexed}):
                scores = [indexed.get((epoch, population, arm)) for arm in arms]
                formatted = ["pending" if row is None else f"{row['exact_matches']}/{row['examples']}"
                             for row in scores]
                results.append(f"| {epoch} | {population} | {formatted[0]} | {formatted[1]} |")
            if not indexed:
                results = ["", "Generation evaluations are pending."]
            report_path.write_text(before + start + "\n".join(results) + "\n\n" + analysis + "\n" + end + after,
                                   encoding="utf-8")


if __name__ == "__main__":
    main()
