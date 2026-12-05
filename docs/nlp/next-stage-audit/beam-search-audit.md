# Constrained beam-search audit

The prefix recognizer is compatible with beam search in principle: validity is a pure function of decoded prefix and its caches are reusable. The current translator is configured for `num_beams=1`; its prefix callback and diagnostics assume one generated sequence. Transformers can supply a beam-aware prefix callback, but the implementation must map each flattened beam row to its own decoded prefix and must return correct tokens after beam reorder.

Required work: verify batch/beam indices; isolate or safely share recognizer caches; handle EOS only for complete grammars; retain completed hypotheses; enforce byte and token limits; report constraint failure/truncation per beam; request `num_return_sequences=k` and scores; apply explicit length normalization; deduplicate canonical structures; and validate every returned candidate through the authoritative parser/validator. A custom search is unnecessary initially unless Transformers cannot preserve completed constrained hypotheses or profiling exposes callback overhead.

Caching recognizer chart states by tokenized grammar prefix should reduce repeated work, but tokenizer decoding per expansion is likely dominant. Memory grows roughly with beam width times KV cache; callback CPU cost also grows with beams. Benchmark width 1, 3 and 5 on both validations with identical max length.

Report top-1 canonical exact match, top-k oracle exact match, executability, distinct executable canonical candidates, median/p95 latency and truncation. Oracle is diagnostic only. Continue to reranking if top-3 oracle improves by ≥5 points while producing useful diversity. Candidate-only rerankers may use model log probability, structural validity, length calibration, input-output lexical alignments and a separately trained reference-free compatibility score; they must not access reference grammar.

