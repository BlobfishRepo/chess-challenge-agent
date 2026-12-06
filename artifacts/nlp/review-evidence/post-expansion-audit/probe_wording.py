"""Small exploratory validation-only wording intervention."""
from collections import Counter
import csv
import json

from chess_app.nlp.contracts import TranslationResult, meaning_key
from chess_app.nlp.model import Seq2SeqTranslator
from pathlib import Path

OUT = Path(__file__).resolve().parent
REWRITES = {
    "EX000097": "The challenge fails if you make a move that gives check, makes a capture, or does both.",
    "EX000154": "The challenge fails if you make a capture with any of your non-pawn pieces.",
    "EX000353": "The challenge fails if you castle, whether kingside or queenside.",
    "EX000427": "The challenge fails if you make a capture with a pawn.",
    "EX000555": "The challenge fails whenever you move a non-pawn piece to a square on file A.",
    "EX000602": "After a move by either player, the challenge fails if any of your pawns is next to an opponent pawn horizontally, vertically, or diagonally.",
    "EX000638": "Within the first 10 plies, you must make at least one capture.",
    "EX000640": "When you win, you must still have one or more of your own pawns on the board.",
    "EX000643": "You must move a knight and then move a rook on a strictly later ply. Moving a rook before the outstanding knight milestone fails the challenge.",
    "EX000646": "In each complete non-overlapping block of 16 plies starting at ply one, you must move a knight at least once. Ignore any incomplete final block.",
    "EX000661": "Your winning move must both move a knight and give checkmate.",
    "EX000671": "If you castle, there must already have been a strictly earlier ply on which you made a capture. Castling is optional.",
}


def main():
    with (OUT / "prediction-comparison.csv").open(encoding="utf-8", newline="") as stream:
        examples = [dict(row, rewrite=REWRITES[row["example_id"]]) for row in csv.DictReader(stream)
                    if row["example_id"] in REWRITES]
    results = []
    for label, path in {
        "baseline": "generic-core-base-native-30ep-20261205",
        "expanded": "expanded-synthesis-base-native-30ep-v1",
    }.items():
        translator = Seq2SeqTranslator(Path("runs") / path / "best", torch_threads=2)
        for example in examples:
            reference = TranslationResult("translated", (example["reference"],))
            inspection = translator.inspect(example["rewrite"])
            translated = inspection.get("translation")
            exact = bool(translated and meaning_key(TranslationResult.from_dict(translated)) == meaning_key(reference))
            before = example[label + "_exact"] == "True"
            prior = example[label + "_prediction"]
            changed = ((translated or {}).get("rules") or [""])[0] != prior
            transition = ("remained correct" if before and exact else "became correct" if exact else
                          "became incorrect" if before else "changed while incorrect" if changed else "same incorrect")
            results.append({"model": label, "example_id": example["example_id"], "dataset": example["dataset"],
                            "original_exact": before, "rewrite_exact": exact, "transition": transition,
                            "original_prediction": prior, **inspection})
        del translator
    with (OUT / "wording-diagnostic.jsonl").open("w", encoding="utf-8") as stream:
        for example in examples:
            fields = ("example_id", "dataset", "text", "rewrite", "reference")
            stream.write(json.dumps({key: example[key] for key in fields}, ensure_ascii=False) + "\n")
    summary = {label: Counter(row["transition"] for row in results if row["model"] == label)
               for label in ("baseline", "expanded")}
    (OUT / "wording-diagnostic-results.json").write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
