"""Compare exact token masks with and without the shared lexical caches."""
import json
from pathlib import Path
from time import perf_counter

from transformers import AutoTokenizer

from chess_app.nlp.constrained_decoding import PrefixAllowedTokens

OUT = Path(__file__).resolve().parent
IDS = {"EX000517", "EX000556", "EX000593", "EX000657", "EX000674", "EX001931"}


def main():
    tokenizer = AutoTokenizer.from_pretrained("runs/expanded-synthesis-base-native-30ep-v1/best",
                                             local_files_only=True)
    with (OUT / "predictions.jsonl").open(encoding="utf-8") as stream:
        candidates = [c["token_ids"] for row in map(json.loads, stream)
                      if row["beam_width"] == 3 and row["example_id"] in IDS for c in row["candidates"]]
    prefixes = [ids[:i] for ids in candidates for i in range(10, len(ids) - 1, 11)]
    measurements = {}
    outputs = []
    for mode in ("uncached", "cached"):
        adapter = PrefixAllowedTokens(tokenizer)
        if mode == "uncached":
            adapter.recognizer._lex = adapter.recognizer._lex_uncached
            adapter.recognizer._scoped_variables = adapter.recognizer._variable_context
        started = perf_counter()
        outputs.append([adapter(0, ids) for ids in prefixes])
        measurements[mode] = perf_counter() - started
    assert outputs[0] == outputs[1]
    print(json.dumps({"prefixes": len(prefixes), "identical_token_lists": True,
                      "elapsed_seconds": measurements}, indent=2))


if __name__ == "__main__":
    main()
