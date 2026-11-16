# Realistic challenge labeling and local training

The complete labeling file is
[annotations/realistic-v2/TRANSLATIONS.md](../annotations/realistic-v2/TRANSLATIONS.md).
It covers all 153 attachment lines and eight supplied table rows, linked into
159 distinct texts. There are 24 executable translations, 114 unsupported
challenges, and 21 requests needing clarification. These are AI-authored labels
requested by the user, explicitly not human-reviewed approvals.

Unsupported labels retain the whole challenge. For example, forced captures
need an alternative-move query; a bare `CHALLENGE(FORBID(NOT(CAPTURE(T))))` would wrongly
require a capture when none exists. Victim types, history, engine judgments,
clocks, chat, and altered chess legality are not invented as new predicates.

The references were checked on 22,792 legal moves against separately written
chess predicates. Selected distinguishing fixtures cover actor scope, both
colors, quiet moves, captures, castling, en passant, promotions, initial pawn
moves, and region crossings. They provide sampled semantic evidence, not a proof
of equivalence over every chess game.

## Labeling details

- The repo says `Pawns cannot capture.` for CH000111; the user's table says
  `Your pawns cannot capture.` These remain separate global and SELF examples.
- `IN(TYPE(MAN(T)),PIECE)` correctly forbids non-pawn captures for pawn-only
  capture challenges, including king captures, since PIECE excludes pawns.
- Odd destination ranks use four OR/EQ comparisons instead of an unsupported
  literal set. The passive captured-square wording in CH000013 remains
  ambiguous because en passant distinguishes victim and destination squares.
- Queenside castling changes the rook's square color even though the king
  keeps its color. The CH000048 label includes that secondary movement.
- In standard chess a pawn cannot return to its initial rank. Direction-aware
  rank 2->3 or 7->6 detects a single-square first move without inventing history
  functions; later promotions on rank 7->8 or 2->1 remain allowed by that rule.

## Frozen dataset and protocol

`artifacts/nlp/.archive/realistic-dataset-v2/` contains the historical materialized dataset:

| Split | Examples | Translated | Unsupported | Ambiguous |
| --- | ---: | ---: | ---: | ---: |
| Training | 280 | 133 | 120 | 27 |
| Validation | 34 | 27 | 4 | 3 |
| Test | 37 | 27 | 7 | 3 |

Training combines the realistic labels, 39 additional nonduplicate developer
references, and explicitly marked AI paraphrases. Old inspected failure probes
are deliberately retired into training. New validation/test wording does not
overlap training or the earlier inspected wording sets. Input hashes, parent
relationships, and target inventory are checked on load.

This is the explicit `known_meaning_wording_v1` protocol: target meanings and
reused fixture positions deliberately overlap. It measures new wording of the
27 known restrictions, not novel-rule construction, independent human labeling,
or source-video-held-out generalization. The original grouped-split loader is
unchanged in this respect and still rejects cross-split meaning leakage.

## Local training

`chess_app/nlp/known_training.py` now takes an external frozen dataset rather
than a hardcoded seed list. It selects checkpoints using the same learned
catalogue scoring used at inference, with balanced allowed/forbidden behavior
and a false-acceptance penalty. Test data is evaluated only after selection.

The grammar-sequence run is `artifacts/nlp/realistic-local-v2/`. It continues from the
previous local FLAN-T5 checkpoint with native tokenization, eight epochs, batch
size eight, learning rate 0.0003, four CPU threads, seed 42, validation every four
epochs, and a 384-token output limit. All targets round-trip; the longest input
is 110 tokens and the longest target is 178 tokens. No text is truncated.

Reproduce into a **new** output directory:

```powershell
.\scripts\train_nlp_local.ps1 -KnownRules `
  -Dataset artifacts/nlp/.archive/realistic-dataset-v2 `
  -Model artifacts/nlp/.archive/flan-familiar-native-v1/best `
  -Output artifacts/nlp/my-realistic-run `
  -Epochs 8 -BatchSize 8 -LearningRate 0.0003 -Threads 4 -EvalEveryEpochs 4 `
  -AllowAgentLabels -AllowSeedData
```

The explicit flags acknowledge AI-authored labels and developer references;
neither confers human approval. The trainer uses existing local libraries and
model weights. Canonical data, environments, and earlier checkpoints remain
intact. The castling annotation was corrected before completing training on v2.
The superseded v1 labels, dataset, and one-epoch abandoned run were removed
during NLP cleanup; the corrected v2 labels and completed experiments remain.

After completion, `results.json` records selected-checkpoint validation/test
predictions and move metrics, and `best/known_rules.json` links the training-only
catalogue to its data hash and checkpoint epoch. All translations remain
candidates for semantic review before export to a chess policy.

## Selected model: fine-tuned encoder classifier

The generative model reached 16/34 exact validation matches. A validation-only
search over length penalties 0, 0.25, 0.5, 0.75, and 1 retained zero: the other
settings increased false acceptance. No final test predictions were inspected
to make that decision or to choose the encoder comparison.

For this finite inventory, `intent_training.py` fine-tunes the T5 encoder and a
linear classification head directly on 29 meaning classes: 27 grammar targets,
ambiguous, and unsupported. It uses the already-local weights, not a new BERT
download or an API. Rejection outputs use truthful generic explanations; the
annotation file retains detailed capability reasons.

Training used 24 epochs, batch size eight, four CPU threads, seed 42, encoder
learning rate 0.0001 and head learning rate 0.001. Input tokens are mean pooled
with padding masked out. Classification loss gives equal weight to the three
statuses and then equal weight to rule classes within each status. Validation
runs every two epochs. Full encoder and head weights are updated and saved in
safetensors files. The selected epoch was **22**, using the existing semantic
validation criterion; cross-model loss values were not compared.

| Same 34 validation cases | Rule-sequence scoring | Encoder classifier |
| --- | ---: | ---: |
| Exact matches | 16/34 | 22/34 |
| False acceptance among rejected cases | 2/7 | 1/7 |
| Balanced move-behavior agreement | 70.55% | 86.81% |

The locked model-selection record is
`artifacts/nlp/.archive/realistic-model-selection-v1.json`. The source is
`artifacts/nlp/.archive/realistic-intent-v1/best`. The reserved final wording check
then measured **23/37 exact matches**, **416/528 explicit move-fixture matches**,
zero malformed grammar outputs, and **3/10 false acceptance** of rejected
inputs. This remains an experimental model; valid syntax is not correct
meaning. The data and wording probes are AI-authored, not independent human
labels. These scores are not directly comparable to the smaller 15-rule pilot.

On the 159 original labeled source texts (training data), the chosen model
matches 158/159, including 7/8 of the supplied example texts. The remaining
training-text error is important: `Your pawns cannot capture.` is predicted
with OPP instead of SELF. The gold label in TRANSLATIONS.md is correct and
SELF-only. This is evidence of a memorization/generalization gap and remaining
actor confusion, not permission to alter the gold label or claim model safety.
Training-source details are saved in `source-training-fit.json`.

Full held-out predictions are in
[`realistic-intent-v1/results.json`](../artifacts/nlp/.archive/realistic-intent-v1/results.json).
No retraining or tuning was performed on the test failures. They include actor
scope, capture-only negation, some longer spatial rules, and rejection of
history/random-parameter requests.

Run the new model explicitly:

```powershell
.\scripts\try_nlp_model.ps1 -Checkpoint artifacts/nlp/.archive/realistic-intent-v1/best -Interactive
```

The helper detects the saved encoder architecture. Its earlier starter-model
default is retained as a separate experiment; the explicit checkpoint above
selects this new training result. Grammar selection is learned from the input,
with no input template or API fallback, but is limited to the trained inventory.

Reproduce the encoder run into a new directory:

```powershell
.\scripts\train_nlp_local.ps1 -Intent `
  -Dataset artifacts/nlp/.archive/realistic-dataset-v2 `
  -Model artifacts/nlp/realistic-local-v2/best `
  -Output artifacts/nlp/my-realistic-intent-run `
  -Epochs 24 -BatchSize 8 -Threads 4 -AllowAgentLabels -AllowSeedData
```
