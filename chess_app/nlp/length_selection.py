"""Select a fixed candidate-length penalty on validation only, then test once."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chess_app.nlp.catalogue import KnownRuleTranslator
from chess_app.nlp.dataset import load_wording_prepared
from chess_app.nlp.evaluation import evaluate_examples
from chess_app.nlp.io import new_directory, read_json, write_json
from chess_app.nlp.training import checkpoint_score

PENALTIES = (0.0, .25, .5, .75, 1.0)


def select_length(dataset: Path, checkpoint: Path, output: Path, threads: int = 4) -> dict:
    if output.exists() or (checkpoint / "known_rule_scoring.json").exists():
        raise ValueError("Length-selection output/configuration already exists")
    manifest, splits = load_wording_prepared(dataset)
    configuration = read_json(checkpoint / "nlp_configuration.json")
    if configuration.get("split_hashes", {}).get("validation") != manifest["splits"]["validation"]["sha256"]:
        raise ValueError("Use only the checkpoint's declared validation data for selection")
    new_directory(output)
    write_json(output / "plan.json", {"penalties": list(PENALTIES), "selection_data": "validation only",
               "criterion": "Existing validation balanced behavior with false-acceptance penalty and documented tie-breakers; smaller penalty breaks exact ties",
               "checkpoint": str(checkpoint), "dataset": str(dataset), "test_used_for_selection": False})
    translator = KnownRuleTranslator(checkpoint, torch_threads=threads)
    cached = {row["text"]: translator._score(row["text"])[1] for row in splits["validation"]}
    write_json(output / "validation_scores.json", {"targets": [r.to_dict() for r in translator.results],
               "target_token_lengths": [len(t) for t in translator.targets], "sequence_nll": cached})
    trials = []
    for penalty in PENALTIES:
        class CachedTranslator:
            def translate(self, text):
                scores = cached[text]
                index = min(range(len(scores)), key=lambda i: scores[i] / len(translator.targets[i]) ** penalty)
                return translator.results[index]
        report = evaluate_examples(splits["validation"], CachedTranslator())
        trials.append({"length_penalty": penalty, "metrics": report["metrics"],
                       "score": list(checkpoint_score(report["metrics"], 0))})
    selected = max(trials, key=lambda trial: (*trial["score"], -trial["length_penalty"]))
    scoring = {"checkpoint_epoch": configuration["checkpoint_epoch"],
               "validation_sha256": manifest["splits"]["validation"]["sha256"],
               "length_penalty": selected["length_penalty"], "test_used_for_selection": False,
               "formula": "summed token NLL including EOS / target token count ** length_penalty",
               "note": "Validation-tuned ranking adjustment, not calibrated semantic confidence."}
    write_json(output / "validation_selection.json", {"trials": trials, "selected": scoring})
    write_json(checkpoint / "known_rule_scoring.json", scoring)
    # Reload the persisted mode; no test scores enter the parameter search above.
    del translator
    translator = KnownRuleTranslator(checkpoint, torch_threads=threads)
    test = evaluate_examples(splits["test"], translator)
    report = {"checkpoint": str(checkpoint), "scoring": scoring, "validation_trials": trials,
              "validation": selected["metrics"], "test": test, "test_evaluated_after_selection": True,
              "limitations": manifest["limitations"]}
    write_json(output / "results.json", report)
    return {"checkpoint": str(checkpoint), "length_penalty": scoring["length_penalty"],
            "validation": selected["metrics"], "test": test["metrics"], "limitations": report["limitations"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(select_length(args.dataset, args.checkpoint, args.output, args.threads), indent=2))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
