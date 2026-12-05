# Grammar-aware FLAN-small investigation

The failed grammar-aware run had a **pretrained weight preservation bug**. FLAN-small's configuration declared tied word embeddings, but its checkpoint contained separate input embeddings and language-model head weights. Transformers preserved the separate tensors at load time. Resizing then recomputed ties from the configuration and replaced the pretrained output head with the input embedding matrix.

The loaded matrices had standard deviations of 13.52 (input) and 1.29 (output). The old resize changed existing output weights by up to 176.67. The fix makes the resize respect the model's actual loaded tying. Under the repaired resize, the old input and head rows were unchanged, the original-vocabulary logits on an identical input matched exactly, and T5's decoder scaling stayed unchanged. Both new input and output rows received nonzero gradients and were present in the optimizer. A temporary save/reload retained the vocabulary, preserved the untied head, and produced identical logits. These probes used a fresh copy of the cached pretrained model.

The tokenizer reported 80 grammar-token additions or registrations. Its addressable vocabulary grew from 32,100 to 32,160 IDs. The stored model had 32,128 embedding rows before the change, so resizing appended 32 rows. The remainder fit in previously allocated vocabulary slots. The probe checked grammar round trips using the training tokenizer, 256/384 limits, padded inputs, masked label padding, and EOS. A simple and a long reference sequence passed each constrained token step through EOS in both tokenizer modes. Tokenizer extension does not change the reference grammar.

## Why all predictions were AMBIGUOUS

Saved epoch 5 and epoch 10 outputs each had **127 completed AMBIGUOUS generations**. They were not truncations or timeout conversions. The generation path reports missing EOS as an invalid output, and the stored logs contained completed, parsed AMBIGUOUS statuses.

Replaying EX000097 against the saved legacy final checkpoint produced a malformed, status-less string unconstrained and an explicit AMBIGUOUS status followed by EOS under constraints. All three status tokens were legal at generation start. The raw first-token probabilities for the respective status IDs were approximately 0.002076 for AMBIGUOUS, 0.00001464 for TRANSLATED, and 0.00000727 for UNSUPPORTED. Restricting the initial choice to legal prefixes exposed the model's preference. It did not force AMBIGUOUS. The raw token IDs and generated strings are in the [legacy checkpoint replay](legacy-checkpoint-replay.json).

## Bounded memorization test

Each arm started from fresh cached FLAN-small weights. All eight rows came exclusively from Generic Core training. The arms used identical examples, seed and learning rate, with all eight examples in each optimizer update. Generation used a 160-token cap that exceeded every chosen target length. Exact match uses the same canonical target comparison as training validation. These are memorization scores on the eight gradient-update examples.

| Arm | Updates | Initial → final teacher-forced loss | Unconstrained exact / executable | Constrained exact / executable |
|---|---:|---:|---:|---:|
| Native | 300 | 4.2112 → 0.00009 | 8/8 · 8/8 | 8/8 · 8/8 |
| Grammar-aware, old resize | 300 | 499.8414 → 3.6028 | 0/8 · 0/8 | 0/8 · 1/8 |
| Grammar-aware, fixed resize | 300 | 8.5330 → 0.1849 | 3/8 · 3/8 | 4/8 · 8/8 |
| Grammar-aware, fixed resize | 500 | 8.5330 → 0.0221 | 7/8 · 8/8 | 7/8 · 8/8 |

Loss is averaged over nonpadding target tokens. Token boundaries differ, so absolute native and grammar-aware losses do not have a one-to-one interpretation. The like-for-like grammar-aware comparison isolates the resize failure. Mean first-token TRANSLATED probability after 300 updates was about 0.938 for the fixed arm and (3.2\times10^{-10}) for the old arm. The fixed arm learned substantially, but one of eight examples still differed canonically after 500 updates. Neither these data nor the old broken full run establish performance on unseen challenges.

[300-update results and raw predictions](tiny-overfit.json) · [500-update fixed arm](tiny-overfit-fixed-500.json) · [Pretrained logit preservation](pretrained-logit-preservation.json) · [Tokenizer and prefix probes](tokenizer-and-prefix-probes.json)

## Performance

| Arm | Optimizer time | Mean optimizer batch | Final teacher-forced batch | Unconstrained decode, eight rows | Constrained decode, eight rows | Constrained tokens / cap hits |
|---|---:|---:|---:|---:|---:|---:|
| Native, 300 | 20.89 s | 69.6 ms | 31.9 ms | 3.00 s | 7.85 s | 340 / 0 |
| Old grammar, 300 | 20.24 s | 67.5 ms | 28.9 ms | 6.83 s | 21.45 s | 1153 / 7 |
| Fixed grammar, 300 | 21.84 s | 72.8 ms | 34.6 ms | 2.19 s | 3.59 s | 235 / 0 |
| Fixed grammar, 500 | 36.49 s | 73.0 ms | 34.8 ms | 2.23 s | 8.11 s | 253 / 0 |

Each update is one full pass over the eight-example probe. This is not a prediction of full-dataset epoch time. The constrained callback accounted for 10.75 s of the old grammar arm's 21.45 s, versus 1.36 s of 3.59 s for the fixed 300-update arm. Eight tokenizer encode and target round-trip checks took under 7 ms in either mode. The long, correct reference path took approximately 1.4–1.5 s to walk the prefix filter in both modes, despite the grammar-aware sequence using fewer tokens. This points to prefix filtering and prolonged malformed generation as relevant costs, rather than simple tokenizer conversion. Experiments ran on the local CUDA GPU. No GPU-utilization average or full-dataset validation speedup was measured.

The decoder now reuses the device-side masks for free-text rejection states, rather than rebuilding the broad vocabulary mask at each token. Both the stock and optimized paths produced identical token IDs on the saved legacy replay and the paired tiny probes. A 64-call rejection-mask microbenchmark took 0.165 s with the stock processor and 0.005 s with the new one. The saved checkpoint's short, complete replay showed no end-to-end speedup in this sample (0.27–0.29 s stock, 0.45 s cached). The arm-to-arm gains above include improved model outputs and fewer generated tokens and cannot be attributed to the mask optimization alone. No grammar, status, byte budget or EOS eligibility was relaxed.

## Next run

Keep native FLAN as the control and train the repaired grammar-aware arm from fresh pretrained weights. Use generated validation every five epochs initially, with teacher-forced validation loss every epoch. Keep constrained validation and the same Core NLP checkpoint selection criterion. Review the first scheduled decode pass for completion rate, exact match and latency before comparing results. The prior grammar-aware checkpoint was trained with a replaced head and should not seed this comparison.

```powershell
& .\.venv\Scripts\python.exe -B -m chess_app.nlp train `
  --dataset-id DS000009 `
  --validation-dataset-id DS000009 `
  --validation-dataset-id core-nlp `
  --selection-policy canonical --selection-dataset core-nlp `
  --allow-agent-labels --allow-seed-data `
  --model google/flan-t5-small `
  --revision 0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab `
  --tokenizer-mode grammar --device cuda `
  --epochs 10 --batch-size 4 --learning-rate 0.0003 --seed 20261204 `
  --eval-every-epochs 5 --max-input-tokens 256 --max-output-tokens 384 `
  --progress-every 25 `
  --output runs/generic-core-small-grammar-fixed-20261205
```

Use `python -m nlp_data.debug_grammar_aware --help` for the bounded diagnostic driver. The driver uses a local pretrained snapshot and verifies the fixed arm through a temporary checkpoint. The existing baseline runs are untouched. The targeted regression suite passed **107 tests**. No full training run or Core test evaluation was started.
