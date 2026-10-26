# First FLAN-T5 fine-tuning pilot

This is an actual fine-tuning run of pretrained `google/flan-t5-small`, completed
October 22, 2026. It is separate from the template baseline and the tiny random
model used for software tests.

Subsequent work on October 23 added native tokenization, final checkpoints,
validation-loss tie-breaking, and raw generation logs. The separate
[three-example learning check](FLAN_T5_SANITY_CHECK.md) records the results.
The failed run documented below is preserved as the original experiment.

**Result: the selected checkpoint is not usable for translation.** Every
validation and reserved test output failed the output contract. The four
recorded generation samples were whitespace without EOS, including sentences
present in training. No grammar was accepted or substituted by a template.

## Experiment

| Setting | Value |
| --- | --- |
| Pretrained revision | `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab` |
| Dataset | Developer starter references only; no collected human grammar labels |
| Training / validation / test examples | 30 / 9 / 10 |
| Epochs / batch size | 10 / 4 |
| Learning rate / seed | 0.0003 / 42 |
| Device / CPU threads | CPU / 2 |
| Maximum input / generated tokens | 256 / 128 |
| Optimizer | AdamW, all model parameters |
| Training token loss, first to last epoch | 6.6482 to 1.4901 |
| Validation contract failures | 9 of 9 at every epoch |
| Selected checkpoint | Epoch 1; all selection metrics tied and the implementation retained the first tie |
| Reserved test contract failures | 10 of 10 |
| Reserved test canonical / fixture agreement | 0% / 0% |

Ten epochs were executed, but `best/` contains the selected epoch-1 weights,
not the final epoch's weights. The original trainer saves only the selected
checkpoint. Later epoch reports remain available; later weights were not saved.
This selection behavior limits what can be concluded about the final weights.

The falling teacher-forced loss does not establish reliable free generation.
These results do not isolate whether the main problem is token/vocabulary
adaptation, optimization, output formatting, or dataset size. More data may
help, but it is not the only hypothesis to investigate.

## Files

Under `artifacts/nlp/flan-pilot-v1/`:

- `configuration.json`: exact model revision, dependencies, settings, and dataset hashes.
- `epoch-001.json` through `epoch-010.json`: loss and complete validation reports.
- `training_summary.json`: selection rule and epoch history.
- `best/`: real fine-tuned weights, tokenizer, and inference configuration.
- `test-results.json`: reserved test metrics and individual failures.
- `generation-samples.json`: actual raw text and validation errors for four inputs.

The weights and download cache are locally Git-ignored after completion; reports
and metadata remain visible. Existing source data, ignored virtual-environment
files, and earlier chess checkpoints were not overwritten.

## Try actual model generation

From the repository root:

```powershell
.\scripts\try_nlp_model.ps1 -Text "Do not move your queen." -Checkpoint artifacts/nlp/flan-pilot-v1/best -ShowRaw
.\scripts\try_nlp_model.ps1 -Text "Only capture with pawns." -Checkpoint artifacts/nlp/flan-pilot-v1/best -ShowRaw
.\scripts\try_nlp_model.ps1 -Text "Your pawns cannot capture." -Checkpoint artifacts/nlp/flan-pilot-v1/best -ShowRaw
```

The helper selects the seq2seq backend; these commands explicitly select the
original failed checkpoint. Its current default selects the broader
[local pilot](LOCAL_TRANSLATOR.md); the explicit checkpoint and `-ShowRaw`
arguments above preserve this experiment's diagnostic behavior. It uses the
existing Python executable with isolated optional libraries installed under
`$env:LOCALAPPDATA/chess-nlp-libraries/flan-pilot-v1`. It restores the shell's
working directory and PYTHONPATH after execution. It does not modify `.venv`.
This library location is local to this machine; on another machine, install the
optional requirements in a new environment as described in the full guide.

The output includes `raw_generation`, `finished`, `translation`, and
`validation_error`. On this checkpoint, expect failed generation rather than
valid grammar. A diagnostic command completing successfully does not mean its
generated text passed validation.

The normal CLI equivalent, in an environment with optional dependencies, is:

```powershell
python -B -m chess_app.nlp translate "Do not move your queen." `
  --backend seq2seq --checkpoint artifacts/nlp/flan-pilot-v1/best --show-raw
```

Without `--show-raw`, invalid generation remains an error. Neither route falls
back to template output. `--show-raw` produces a diagnostic envelope, not an
exportable translation result. Only a successfully validated, semantically
reviewed translation should be passed to the chess policy.

## What to do next

1. Establish a small overfitting sanity experiment: can the model reproduce a
   few training sentence/grammar pairs in free generation? Include completed
   EOS and parse/type validity in the success criterion. Failure here calls for
   investigating training and serialization before scaling up data collection.
2. Improve experiment observability: save final as well as best weights, record
   raw validation generations, and use validation token loss to break ties when
   generation metrics are identical. These changes were subsequently implemented;
   they were not features exercised by this original run.
3. Compare retaining pretrained subword tokenization against the current added
   grammar-token vocabulary, checking lossless target round trips in either case.
4. Once the small learning check works, annotate a broader batch of real
   collected challenges with grammar targets and independent move fixtures.
5. Select models on validation results. Do not keep tuning against this already
   inspected test split; use an additional independent final benchmark for
   subsequent claims.

Constrained decoding can later help structural validity. It will not establish
that a valid rule expresses the intended sentence.

The diagnostic/inspection changes were checked with 28 passing NLP tests,
including the real tiny-transformer training/save/load test. That is software
verification, separate from the failed quality results of this pretrained pilot.
