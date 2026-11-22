# NLP runtime

This package contains translation contracts, model backends, training,
evaluation, and deterministic grammar-first synthesis. Registry data management
is exposed by `python nlp_data/main.py`; model operations are exposed by
`python -m chess_app.nlp`.

The model CLI intentionally does not contain annotation queues, interactive
review, legacy exports, or dataset materialization. See
`docs/NATURAL_LANGUAGE_PIPELINE.md`.

## Grammar-constrained decoding

The seq2seq backend uses Grammar v1.1 constraints during greedy generation by
default:

```powershell
python -m chess_app.nlp translate "You cannot capture." --backend seq2seq `
  --checkpoint <checkpoint> --show-raw
```

The decoder uses the registered grammar functions and value types to exclude
invalid token continuations and permits EOS only for a complete expression.
The authoritative parser, static validator, canonical serializer, 512-byte
grammar limit, and checkpoint token limit still run after generation. Use
`--unconstrained-decoding` to opt out for baseline comparison. Python callers
can likewise pass `constrained=False` to `generate_text()`, `translate()`, or
`inspect()`.

Quantifier bindings are tracked while recognizing prefixes and are checked
again by the final validator. Free-text `AMBIGUOUS` and `UNSUPPORTED` reasons
are governed by the existing output contract but are not grammar-constrained.
Constraint callbacks add inference latency; use matched evaluation before
enabling them for latency-sensitive workloads. The comparison helper accepts
`--example-id` repeatedly for targeted regressions and reports both mean and
median latency.
