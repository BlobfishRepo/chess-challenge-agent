# Our local natural-language-to-grammar model

The preferred implementation is **a locally fine-tuned FLAN-T5-small model**.
The pretrained weights are the starting point; our sentence-to-chess-grammar
examples update those weights. The resulting checkpoint runs locally and
requires no hosted model API or API key.

T5 generates a target sequence from an input sequence, matching the English
sentence to grammar task directly. BERT is an encoder model and can be used
with rule-category and parameter prediction heads followed by a deterministic
grammar builder. That is useful for a fixed catalogue, but it is a different
modeling approach and requires additional labels and implementation. Switching
to BERT would not eliminate the need for labeled examples.

The existing parser, type checker, byte limit, and chess evaluator remain the
execution boundary. A generated rule is a candidate until its meaning has been
reviewed. There is no template or API substitution during local model inference.

## Run it now

```powershell
.\scripts\try_nlp_model.ps1 -KnownRules -Text "You may capture only with pawns."
.\scripts\try_nlp_model.ps1 -KnownRules -Interactive
```

The helper defaults to `artifacts/nlp/.archive/flan-familiar-native-v1/best`. It loads the
model once in interactive mode; a blank input exits. No API key or service is
used. Add `-ShowRaw` to inspect model diagnostics, or `-Output` on a single
translation to save a new candidate JSON file for review/export. Existing files
are refused. Omit `-KnownRules` for free grammar generation.

Known-rule mode scores complete training targets under the fine-tuned model and
selects the target with the lowest summed token negative log likelihood,
including EOS. The 21 candidate strings cover 15 specific starter restrictions
and six rejection explanations. The catalogue is derived only from training
labels and linked to the checkpoint epoch and training hash. It performs no
input sentence template matching and does not repair or replace an attempted
free generation. This is a finite semantic selection task, not open-ended rule
construction: a new piece, file, distance value, or combination absent from the
catalogue cannot be emitted in this mode. Relative scores are not calibrated
confidence.

## Results for the selected known-rule checkpoint

The second pilot selected epoch 10 using its 21 validation sentences. All 24
test wording probes were fixed before training finished; they were not used for
weight optimization, checkpoint selection, or choosing the scoring formula.
The known-rule decoding mode was chosen from observed validation syntax errors.
Its formula and training-only catalogue were fixed before inspecting the final
wording-test predictions. These are small developer diagnostics with shared
meanings and reused fixtures, not independent human annotations or evidence of
broad challenge coverage.

| Evaluation | Free generation | Known-rule scoring |
| --- | ---: | ---: |
| Exact starter training matches | 49/49 | 49/49 |
| Exact validation matches | 14/21 | 16/21 |
| Exact wording-test matches | 16/24 | 20/24 |
| Invalid wording-test outputs | 3/24 | 0/24 |
| Explicit move-fixture agreement on wording test | 100/130 | 122/130 |
| False acceptance among six rejected wording probes | 0/6 | 1/6 |

The last row matters: removing malformed syntax does not guarantee the right
meaning or a correct rejection. Known-rule mode still gets these four probes
wrong:

- `You must use a pawn whenever you capture.` reverses the pawn restriction.
- `Castling is forbidden for you.` becomes a pawn-capture restriction.
- `None of your non-pawn pieces may finish a move on file a.` becomes a
  pawn-only capture restriction.
- `Your next move must match your previous move.` incorrectly receives
  executable rules instead of being rejected as unsupported.

It correctly translates both `Only capture with pawns.` and
`Your pawns cannot capture.` to distinct, opposing restrictions in an actual
interactive CLI check. The wording probes also confirm the source sentence
`Chess, but you can only capture with pawns.`, opponent actor scope, king/castling
exceptions, diagonal movement, and odd-rank captures. Review outputs before
applying them to chess. This is a working local prototype, not an unattended
general translator.

Full predictions and move checks are preserved in
[`results.json`](../artifacts/nlp/.archive/flan-familiar-native-v1/results.json) and
[`known-rule-results.json`](../artifacts/nlp/.archive/flan-familiar-native-v1/known-rule-results.json).

## October 24 local training pilot

`artifacts/nlp/flan-local-native-v3/` is the new bounded training run. It starts
from the original cached pretrained snapshot, rather than the old three-example
memorization checkpoint or the failed vocabulary-expansion pilot.

| Setting | Value |
| --- | --- |
| Base model | `google/flan-t5-small`, cached revision `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab` |
| Tokenizer | Native pretrained vocabulary |
| Dataset | Existing frozen developer pilot; 30 train / 9 validation / 10 test |
| Training budget | 20 epochs, batch size 8, learning rate 0.001 |
| Device | CPU, two PyTorch threads; installed PyTorch has no CUDA support |
| Seed | 42 |
| Generation checks | Every five epochs and at the final epoch |
| Selection | Validation balanced move behavior with false-acceptance penalty; then documented tie-breakers |

An initial 80-epoch attempt was stopped after measured timing indicated roughly
half an hour of CPU work. It produced no checkpoint; its abandoned logs were
removed during NLP cleanup. The completed v3 pilot and its results are retained.

This is still developer reference data, not independently reviewed collected
annotations. The ten original pilot test examples were already inspected in
earlier work and are therefore a regression diagnostic, not a fresh final
benchmark. Twenty-four additional wording probes were frozen before this run
finished in `artifacts/nlp/local-native-v3-probes.json`; they share known starter
meanings and reused fixtures and are not used for optimization or checkpoint
selection. Reports distinguish familiar and untrained rule families.

The run completed and selected epoch 10 using validation alone. It produced
zero canonical matches on the nine primary validation examples; it does not
establish generalization to unseen rule families. The separately retained final
epoch-20 checkpoint reproduced all 30 training examples after reload, and
matched 13/24 frozen wording probes. Those probes mix familiar and untrained
families and remain a diagnostic. Full results are in
`artifacts/nlp/flan-local-native-v3/last-fit-and-probes.json`. The final checkpoint
was chosen as the predeclared initialization for the known-rule experiment,
before inspecting these probe results. A decreasing teacher-forced loss by
itself does not establish translation quality.

## Known-rule wording pilot

For the first practical scope, a second experiment fine-tunes the 15 translated
starter rule families plus the rejection examples, and evaluates new wording
of those known meanings. This is implemented in `chess_app/nlp/familiar.py`.
Its frozen plan is `artifacts/nlp/familiar-wording-v1-plan.json`.

The experiment trains on all 49 starter examples, selects on 21 different
developer-authored sentences, and evaluates the 24 frozen wording probes only
after selection. No input text overlaps across these sets. Rule meanings
deliberately overlap: this measures new wording of known restrictions, rather
than new-rule construction. It does not use or weaken the primary grouped
splitter. The original pilot's held-out examples become training examples in
this separate experiment and must not be reported as held-out evidence for it.

The new run is `artifacts/nlp/.archive/flan-familiar-native-v1/`, initialized from the
first pilot's final checkpoint. It uses a learning rate of 0.0003 and four CPU
threads. Evaluation and model selection use validation data only; final probe
results are diagnostic and are not used to revise the same run.

The two reported decoding modes use the same saved epoch-10 weights. The
unconstrained generator's validation results selected those weights. No
checkpoint was reselected using catalogue-mode test results. The scoring plan
is preserved under `known-rule-decoding-plan.json`.

Final software checks: 173 project/data-collection tests passed, with the
optional training module skipped in the base environment; all three real tiny-T5
training/scoring tests passed separately with the existing isolated libraries.
The actual trained checkpoint also passed the two-input interactive CLI check.
The existing environments, canonical source data, and earlier checkpoints were
not rewritten.

## Retraining and data work

To train another pilot into a new directory using the existing isolated local
libraries and cached original model when available:

```powershell
.\scripts\train_nlp_local.ps1 -Output artifacts/nlp/my-new-local-run -AllowSeedData
```

For a prepared dataset of reviewed collected labels, pass `-Dataset` and omit
`-AllowSeedData`. Existing output directories are refused. The launcher restores
the prior `PYTHONPATH` and does not install into the existing environment. On a
machine without the cached model, the standard pretrained download is used
unless `-LocalFilesOnly` is specified.

Add reviewed sentence/grammar pairs and distinguishing move fixtures, especially
contrasts for actor scope, negation, exceptions, and multiple clauses. Keep
ambiguous and unsupported labels. Freeze fresh evaluation data before tuning.
The current turn-local grammar cannot express history or temporal objectives;
those require language and evaluator extensions as well as translation data.

## References

- [FLAN-T5-small model card](https://huggingface.co/google/flan-t5-small)
- [BERT paper](https://aclanthology.org/N19-1423/)
