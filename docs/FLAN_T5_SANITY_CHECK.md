# FLAN-T5 learning check — October 23, 2026

The saved FLAN-T5-small checkpoint now generates the correct grammar for three
training sentences. This is a successful memorization sanity check, not a broadly
accurate natural-language translator. Only one of three separate paraphrases
matched its target exactly.

## Try the learned checkpoint

From the repository root:

```powershell
.\scripts\try_nlp_model.ps1 -Text "Your pawns cannot capture." -Checkpoint artifacts/nlp/flan-sanity-native-v1/best -ShowRaw
.\scripts\try_nlp_model.ps1 -Text "Only capture with pawns." -Checkpoint artifacts/nlp/flan-sanity-native-v1/best -ShowRaw
.\scripts\try_nlp_model.ps1 -Text "Do not move your queen." -Checkpoint artifacts/nlp/flan-sanity-native-v1/best -ShowRaw
```

These commands explicitly select `artifacts/nlp/flan-sanity-native-v1/best`.
The helper's default subsequently moved to the broader
[local pilot](LOCAL_TRANSLATOR.md). It uses
actual model generation with no template fallback and shows both the raw text
and the parsed result. It reuses the isolated NLP dependencies already installed
on this machine; it does not modify the existing ignored virtual environment.

The three reference outputs, with whitespace normalized, are:

```text
CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),AND(EQ(TYPE(MAN(T)),PAWN),CAPTURE(T)))))
CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),AND(NEQ(TYPE(MAN(T)),PAWN),CAPTURE(T)))))
CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),QUEEN))))
```

Notice the `EQ` versus `NEQ` difference: preventing pawn captures and allowing
captures only with pawns are opposite restrictions on the capturing unit.

## What changed

The original pretrained pilot added grammar tokens and retained epoch 1 because
every generated validation score tied at zero. The final weights were not saved,
which made later-epoch diagnosis impossible.

The training implementation now:

- Preserves the pretrained tokenizer by default (`--tokenizer-mode native`).
  All 49 starter targets round-trip without unknown target tokens or changes to
  parsed meaning; the longest native target is 78 tokens. No new grammar tokens
  are needed for these targets. The previous mode is available explicitly as
  `--tokenizer-mode grammar`.
- Measures token-weighted teacher-forced evaluation loss each epoch.
- Breaks equal generated-quality scores using lower evaluation loss, while
  keeping generated behavior/meaning metrics higher priority.
- Saves both `best/` and `last/`, with checkpoint epoch and role metadata.
- Records raw evaluation generations, EOS completion, and validation errors.
- Supports a configurable free-generation evaluation interval and always
  evaluates at the final epoch.

The new `chess_app.nlp.sanity` experiment deliberately trains and evaluates on
the same three inputs until exact fit, or until its epoch limit. This isolates
the basic ability to learn the mapping. It does not use the original pilot's
reserved test split for selection.

## Experiment and results

| Item | Value |
| --- | --- |
| Initialization | Original cached pretrained FLAN-T5-small; not the failed fine-tuned checkpoint |
| Tokenizer | Native pretrained vocabulary; zero added tokens |
| Training examples | Three sentences shown above |
| Update batch size | 3; one optimizer update per epoch |
| Learning rate / seed | 0.001 / 42 |
| Device / threads | CPU / 2 |
| Free-generation check | Every 10 epochs |
| Maximum epoch budget | 120, with stop at exact training fit |
| Actual stop / selected / final epoch | 30 / 30 / 30 |
| Training-set exact grammar matches after checkpoint reload | 3 of 3 |
| Training-set explicit move-fixture agreement | 26 of 26 |
| Paraphrase exact grammar matches | 1 of 3 |
| Paraphrase invalid grammar outputs | 1 of 3 |

At epoch 10, only one grammar matched exactly. At epoch 20, the model still
missed closing parentheses for two sentences. At epoch 30, all three generated
rules matched and their legal-move behavior agreed with the references. The
checkpoint was then saved, reloaded, and checked again successfully.

The separate paraphrase diagnostic exposed remaining weaknesses:

| Input, not used in the three-example fit | Result |
| --- | --- |
| You cannot capture with pawns. | Correct rule |
| You can only capture with pawns. | Valid grammar, wrong meaning: produced the pawn-capture prohibition |
| Your queens cannot move. | Invalid grammar: missing closing parenthesis |

These outcomes show why parser validity alone is insufficient and why the
training-fit score is not evidence of general language understanding. This
checkpoint also has no training examples for ambiguous/unsupported classification
or opponent/global actor scope. Do not assume it handles those cases.

Both tokenization and experiment settings changed relative to the first pilot:
data size, update budget, learning rate, and checkpoint selection differ. This
experiment does not prove that vocabulary expansion alone caused the earlier
failure. It establishes that this pretrained model and training code can learn
these three mappings in free generation under the new configuration.

## Reproducing the check

In a Python environment with the optional NLP requirements installed:

```powershell
python -B -m chess_app.nlp.sanity `
  --output artifacts/nlp/my-new-sanity-run `
  --model google/flan-t5-small --tokenizer-mode native `
  --epochs 120 --eval-every-epochs 10 --learning-rate 0.001
```

The completed run used the local snapshot from the original pilot's model cache
with `--local-files-only`; existing ignored cache files and weights were read
without modification. A new output directory is required. Binary outputs are
marked Git-ignored only after all model writes complete.

Inspect `artifacts/nlp/flan-sanity-native-v1/` for configuration, the three
training records, epoch reports with raw generations, best/final checkpoints,
and `sanity-results.json`. The summary's `validation` fields are reused by the
training code; in this experiment they measure the same training examples.
The configuration explicitly records that evaluation role.

Software checks after the changes: 145 project/data-collection tests passed,
with the optional ML module skipped in that environment; both real tiny-T5
training tests passed separately with the isolated ML dependencies. These test
results are separate from model-quality measurements.

## Next work

1. Add reviewed sentence-to-grammar examples with varied wording and explicit
   contrasts for actor scope, negation, and exceptions. Begin with restrictions
   the current grammar can express; preserve unsupported/ambiguous labels too.
2. Freeze independent evaluation data before expanding training examples. Keep
   paraphrases and near-duplicate meanings grouped for the primary split, and
   label familiar-rule paraphrase probes as a separate diagnostic.
3. Fine-tune on the expanded dataset with the updated native-tokenizer trainer,
   inspect raw errors, and evaluate meaning through legal-move fixtures.
4. Use only semantically approved translations with the chess policy. Do not
   interpret success on these three training sentences as reliable adherence to
   new natural-language challenges.
