# Natural language to chess grammar

Implementation and operating guide. Updated October 25, 2026.

**October 25 labeling batch:** the supplied attachment and table now have
[159 distinct AI-authored labels](../annotations/realistic-v2/TRANSLATIONS.md):
24 executable, 114 unsupported, and 21 needing clarification. The source files
were preserved. The [realistic training report](REALISTIC_TRAINING.md) describes
the 280/34/37 dataset and the external-data known-rule trainer, including
explicit non-human provenance and a separate known-meaning evaluation protocol.
Training is complete. The expanded encoder classifier is at
`artifacts/nlp/.archive/realistic-intent-v1/best`; select it explicitly with
`scripts/try_nlp_model.ps1 -Checkpoint artifacts/nlp/.archive/realistic-intent-v1/best -Interactive`.
It matched 23/37 fresh AI-authored wording tests and still has semantic errors.
The earlier 15-rule checkpoint remains a separate experiment and default.

See [versioned NLP data and results](../artifacts/nlp/README.md) for the files
included in Git. Checkpoint directories and historical experiment output stay
local. On a fresh clone, model inference requires a separately supplied
checkpoint; the template baseline and dataset review work without those weights.

**Preferred direction: our own fine-tuned, locally hosted translator.** Use
FLAN-T5-small as the pretrained initialization, fine-tune on sentence/grammar
pairs, save our checkpoint, and run inference locally. It does not require an
API key. T5 directly supports sequence-to-sequence generation; a BERT approach
would instead need rule classification and parameter extraction, or an added
decoder. See [the local model experiment](LOCAL_TRANSLATOR.md) for the current
training run and its evaluation boundaries.

The local fine-tuned checkpoint is runnable now:

```powershell
.\scripts\try_nlp_model.ps1 -Text "Chess, but you can only capture with pawns."
.\scripts\try_nlp_model.ps1 -Interactive
.\scripts\try_nlp_model.ps1 -KnownRules -Interactive
```

The helper loads `artifacts/nlp/.archive/flan-familiar-native-v1/best`. This developer
pilot was fine-tuned on all 49 starter examples and evaluated separately on
new wording of known meanings. It is a local prototype with measured errors;
review meaning before exporting. `-KnownRules` explicitly limits outputs to the
training catalogue and uses the learned model to rank complete targets.
Omitting that flag uses free seq2seq generation. Neither path substitutes
templates or API calls. See the local report for both evaluation modes.
On the 24 developer wording probes, free generation matched 16 and known-rule
mode matched 20; the latter still accepted one unsupported request. These are
small known-meaning diagnostics, not a broad accuracy guarantee.

The dependency-light template baseline remains available with
`python -B -m chess_app.nlp translate "Your pawns cannot capture."` for its
explicit sentence patterns.

<details>
<summary>Optional API comparison backend (separate from the preferred local model)</summary>

For a same-day route to broader wording, an optional pretrained API backend is
now implemented. It requires no local training or additional packages:

```powershell
.\scripts\try_nlp_api.ps1 -Text "You may capture only with pawns."
```

The script uses `gpt-5.6-terra` by default, or accepts `-Model` with another
available model supporting Structured Outputs. It uses `OPENAI_API_KEY` when
configured; otherwise it prompts for a hidden key and restores the prior
environment after the command. Do not paste credentials into chat or commit
them. A call sends the challenge and grammar specification to OpenAI and incurs
API usage. The local code has been tested with simulated responses; live
connectivity and translation quality have **not** been evaluated because this
environment has no API key.

Direct CLI use, when the key is already configured:

```powershell
.venv/Scripts/python.exe -B -m chess_app.nlp translate "You may capture only with pawns." `
  --backend openai --api-model gpt-5.6-terra
```

The model receives the typed registry and language semantics, and returns strict
JSON. The existing contract then reparses, type-checks, size-checks, and compiles
translated rules. Refusals, incomplete responses, and invalid outputs fail
explicitly. No template or local model is substituted. `--show-raw` exposes model
diagnostics; ordinary output is the existing exportable candidate contract.
Compilation still does not establish correct meaning: review candidates before
export and check real challenge examples before relying on this backend.

For an initial live wiring check, `evaluate --seeds --backend openai --api-model
gpt-5.6-terra` makes 49 API requests. Its results remain a small developer-seed
diagnostic. Use independent reviewed examples for a quality claim. API evaluation
reports record the requested model and prompt version. Local fine-tuning remains
a separate data and evaluation task.

</details>

## What is ready, and what data is missing

The implementation supports a complete development loop: audit source text,
create a grammar annotation queue, record reviewed labels with move fixtures,
freeze dataset splits, translate with a template baseline, fine-tune an optional
seq2seq model, evaluate generated translations, and export approved rules to the
existing chess training environment.

The source audit at implementation time found:

| Item | Count |
| --- | ---: |
| Collected challenge records | 971 |
| Included text records | 135 |
| Included, validated, nonblank, without oversight flag | 134 |
| Pending text records | 814 |
| Excluded records | 22 |
| Source records containing grammar/rules annotation fields | 0 |

The text collection is useful, but it is not yet a supervised grammar dataset.
`isValidated` describes the existing text-review process. It does not mean that
a translation has been checked. Many included texts require functionality
outside the current language. Their inclusion does not imply that v1 can
express them.

There are now **49 developer-authored starter examples**, including the eight
restrictions supplied in the conversation, actor contrasts, and rejection
examples. They cover 15 translated rule groups plus six rejection groups, with
37 translated sentences, six unsupported sentences, and six ambiguous sentences.
They include 256 explicit move-fixture evaluations across the paraphrases.
The 256 count includes reused fixtures; it is not 256 independent positions.

These examples are labeled `developer_seed` / `reference`. They are not human
annotations of collected videos, and are not evidence that a trained model can
handle arbitrary challenges. Their purpose is to establish an executable pilot.

**The updated FLAN-T5 learning check passes all three training examples.** The
first broader starter pilot failed; after trainer changes, a separate small
experiment generated all three rules correctly after 30 updates. Only one of
three additional paraphrases matched, so broader reliability is not established.
See [the learning-check report](FLAN_T5_SANITY_CHECK.md) and the preserved
[first pilot report](FLAN_T5_PILOT.md). The template baseline's 100% score is
separate from these learned-model results.

Subsequently, the October 24 local pilot fit all 49 starter examples and tested
new wording of known rule families. Its results and restricted catalogue mode
are documented in [LOCAL_TRANSLATOR.md](LOCAL_TRANSLATOR.md). The original
three-example check and broader family-held-out experiments are preserved as
separate experiments.

To try actual model generation now:

```powershell
.\scripts\try_nlp_model.ps1 -Text "Your pawns cannot capture."
.\scripts\try_nlp_model.ps1 -Text "Only capture with pawns."
.\scripts\try_nlp_model.ps1 -Text "Do not move your queen."
```

These are starter training sentences. The helper now defaults to the broader
known-rule pilot; to reproduce the earlier three-example demonstration, pass
`-Checkpoint artifacts/nlp/flan-sanity-native-v1/best`. Next, expand independently
reviewed grammar labels and test varied wording and new rules using frozen
evaluation splits.

The final review queue contains six executable baseline candidates, 23 baseline
unsupported decisions, and 105 baseline coverage/ambiguity decisions. These are
suggestions awaiting review, not 134 established grammar annotations. The six
candidates correspond to CH000012, CH000039, CH000050, CH000099, CH000101, and
CH000111.

## Pipeline and trust boundaries

```mermaid
flowchart TD
    Sources[Canonical collected challenge text] --> Audit[Read-only source audit]
    Audit --> Queue[Separate annotation queue]
    Queue --> Review[Human grammar review and move fixtures]
    Review --> Labels[Versioned annotation files]
    Labels --> Splits[Checked, frozen grouped splits]
    Seeds[Explicit developer pilot references] -.-> Splits
    Splits --> Train[Supervised seq2seq training]
    Train --> Model[Best validation checkpoint]
    Text[New challenge sentence] --> Translator[Template or trained translator]
    Model --> Translator
    Translator --> Candidate[Validated candidate or rejection]
    Candidate --> SemanticReview[Semantic approval]
    SemanticReview --> Rules[Grammar file]
    Rules --> Chess[Existing evaluator, move mask, and PPO]
```

The learned component proposes a specification. The deterministic grammar
parser and type checker decide whether it is executable. Move fixtures and
semantic review establish evidence that it expresses the intended challenge.
Compilation by itself does not establish correct meaning.

At deployment, translate once per challenge and reuse the compiled rules. Do
not call the language model for every candidate chess move. The existing chess
evaluator remains authoritative throughout the game.

## Files added

| File in `chess_app/nlp/` | Responsibility |
| --- | --- |
| `contracts.py` | Versioned result contract, grammar compilation, canonical serialization, source hashes, model output format |
| `templates.py` | Conservative, full-sentence template baseline |
| `benchmark.py` | Developer-authored seed sentences and explicit expected move outcomes |
| `dataset.py` | Source audit, pending queue, annotation validation, source freshness, grouped splits, integrity checks |
| `evaluation.py` | Status, canonical-reference, fixture, and legal-move behavioral metrics |
| `model.py` | Optional local seq2seq checkpoint loading and deterministic inference |
| `catalogue.py` | Learned scoring of complete targets from a checkpoint's declared finite catalogue |
| `familiar.py` | Explicit known-rule/new-wording training experiment, separate from family-held-out evaluation |
| `api.py` | Optional pretrained OpenAI Responses backend with strict JSON and existing grammar validation |
| `training.py` | Optional supervised PyTorch/Transformers training and validation checkpoint selection |
| `io.py` | JSON reading and exclusive creation of new artifact files |
| `__main__.py` | CLI commands for the complete workflow |
| `requirements.txt` | Optional model dependencies |

`tests/test_nlp.py` covers the dependency-light pipeline.
`tests/test_nlp_training.py` exercises a real tiny T5 training/save/load workflow
when optional libraries are installed. The tiny model starts with random weights
and is solely an integration test, not a pretrained translator.

Existing grammar, game, RL, source data, local configuration, and training
checkpoints are used through their existing interfaces. Canonical files under
`data/` were not rewritten. The pipeline does not update existing run artifacts.

## Language supported in this version

The translator targets the executable turn-local subset of grammar version
`1.1.0`. It can use the functions already registered in
`chess_app/grammar/registry.py`; it cannot invent new predicates.

Important conventions:

- SELF is the player assigned the challenge. OPP is that player's opponent.
- A rule without an actor guard applies to either player. A violation always
  causes SELF to lose, including an opponent-triggered violation.
- `PIECE` excludes pawns and includes kings. `ALL` includes pawns.
- Moving-unit type is read before the move. A capture-promotion is still a pawn
  move for `TYPE(MAN(T))`.
- `CAPTURE(T)` includes en passant.
- `CHECK(T)` detects check after the move, including discovered checks.
- Castling is a king turn; use `NOT(CASTLE(T))` for a castling exception.
- File/rank names are absolute. Movement deltas reverse both axes for Black.
- `DISTANCE` is Chebyshev distance.
- "Capture on a rank" in the starter example uses the destination square.
  With en passant this differs from the captured pawn's square. Review real
  sentences carefully before choosing that interpretation.
- Literal sets are not parsed. Odd ranks are expanded into an `OR` of four
  `EQ(RANK(TO(T)), n)` comparisons.
- Nonempty translated restrictions must contain at least one rule. Empty
  "standard chess" is intentionally not an NLP translation target in this MVP.

History, deadlines, piece identities across turns, arbitrary board queries,
engine judgments, and altered chess legality need additional language/evaluator
features. A bigger language model cannot supply those missing semantics.

The template baseline recognizes only its explicitly supported full patterns.
Unmatched text becomes `ambiguous` with a baseline-coverage explanation. Certain
history/engine phrases become `unsupported`. These labels are conservative
baseline decisions, not a complete capability classifier. In particular, an
unmatched sentence may be perfectly expressible in the grammar.

## Translation result contract

CLI results use JSON:

```json
{
  "status": "translated",
  "grammar_version": "1.1.0",
  "rules": [
    "CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),AND(EQ(TYPE(MAN(T)),PAWN),CAPTURE(T)))))"
  ],
  "assumptions": [],
  "reason": ""
}
```

Other statuses are `ambiguous` and `unsupported`. Those require a nonblank
reason, empty rules, and empty assumptions. Unknown functions, invalid types,
malformed syntax, unknown status values, extra JSON fields, and incompatible
grammar versions are rejected.

Each JSON array entry must contain exactly one rule. Multiple rules are joined
with newlines. Canonical output is limited to 512 ASCII bytes, matching the
existing PPO grammar observation. Nothing is silently truncated.
Numeric values that serialize to exponent notation are rejected because that
notation is outside the grammar parser's syntax.

Successful `translate` output remains a candidate. It does not set an approved
flag. Unresolved assumptions cannot become supervised labels or exported rules.

## Quick start without a language-model download

Run these commands from the repository root. Your existing environment already
supports the offline pipeline:

```powershell
.venv/Scripts/python.exe -B -m chess_app.nlp audit

.venv/Scripts/python.exe -B -m chess_app.nlp translate "Your pawns cannot capture."

.venv/Scripts/python.exe -B -m chess_app.nlp evaluate --seeds
```

Create a NEW output path for each artifact or dataset. Existing files and
dataset/run directories are refused rather than overwritten:

```powershell
.venv/Scripts/python.exe -B -m chess_app.nlp queue `
  --output artifacts/nlp/my-review-queue.json

.venv/Scripts/python.exe -B -m chess_app.nlp prepare --include-seeds `
  --output artifacts/nlp/my-pilot-dataset

.venv/Scripts/python.exe -B -m chess_app.nlp evaluate `
  --dataset artifacts/nlp/my-pilot-dataset --split validation `
  --output artifacts/nlp/my-validation-report.json
```

The versioned starter dataset is under `artifacts/nlp/.archive/pilot-v1/dataset/`. Create
a new review queue using the command above. Obsolete intermediate snapshots
were removed during NLP cleanup. The latest realistic training data is under
`artifacts/nlp/.archive/realistic-dataset-v2/`.

## Annotating collected challenges

Start with the [current translations](../annotations/realistic-v2/TRANSLATIONS.md)
and [machine-readable labels](../annotations/realistic-v2/labels.json). Each label
records the original text, proposed grammar or rejection reason, and any
legal-move fixtures. These AI-authored labels still require human meaning review.
CH000012's current label supersedes the old standalone draft. To record human
approval, save the reviewed result and fixtures separately and use the `label`
command below with the actual reviewer's name.

`queue` includes only included, validated, nonblank challenge text with no active
oversight flag. Every entry records the challenge ID, exact text SHA-256, source
video, unapproved baseline candidate, and empty target/fixtures.

For one entry:

1. Read the complete sentence and source context where needed.
2. Decide translated, ambiguous, or unsupported for this language version.
3. Write the reviewed result JSON to a separate file.
4. For a translated rule, write legal-move fixtures with both allowed and
   violating examples. Add cases that distinguish plausible wrong translations.
5. Record the label under your name using `label`.

Example fixture file for SELF pawn captures:

```json
[
  {
    "fen": "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1",
    "move": "e4d5",
    "self_color": "white",
    "violated": true
  },
  {
    "fen": "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1",
    "move": "e4d5",
    "self_color": "black",
    "violated": false
  }
]
```

These are a minimum illustration. Add quiet moves, non-pawn captures, en
passant, promotion captures, and positions where Black is actually moving.
Expected fixture outcomes are supplied independently by the annotator; the
pipeline checks that the reference rule agrees with them.

```powershell
.venv/Scripts/python.exe -B -m chess_app.nlp label `
  --queue artifacts/nlp/my-review-queue.json --id CH000012 `
  --result path/to/reviewed-result.json --fixtures path/to/fixtures.json `
  --reviewer "Your name" --group pawn-capture-restrictions `
  --output artifacts/nlp/annotations-v1.json
```

The result and fixtures must match the selected challenge's actual meaning.
CH000012 says only pawns may capture; the earlier pawn-capture prohibition
example would be the opposite rule and must not be used as its label.

For another annotation, pass `--previous artifacts/nlp/annotations-v1.json`
and choose a new `--output .../annotations-v2.json`. Updating an ID replaces its
label in the new annotation version, preserving the previous file.

Use the same `--group` for paraphrases or related challenge families. Grouping
is a dataset design decision; the software cannot discover all semantic overlap.
The `--reviewer` argument is an attestation from the person invoking the command.
The program cannot establish the identity or quality of the human review.

Before approval and dataset preparation, the pipeline rechecks that the source
text hash still matches, the source remains eligible, and its video ID matches.
An edited or excluded source cannot silently retain an outdated approved label.

## Preparing datasets and preventing leakage

Once enough real annotations exist:

```powershell
.venv/Scripts/python.exe -B -m chess_app.nlp prepare `
  --annotations artifacts/nlp/annotations-v20.json `
  --sources data/challenges.json --seed 42 `
  --output artifacts/nlp/reviewed-dataset-v1
```

At least three independent connected groups are required. More are needed for
meaningful status coverage and generalization tests.

The splitter connects examples sharing any of:

- An explicit group/family ID.
- Normalized identical input text.
- The same canonical translated target, ignoring rule ordering and duplicates.
- A source video ID.

Connected examples stay in one split. Groups are shuffled reproducibly and
allocated approximately 70/15/15 to train/validation/test. Status strata are
preserved where there are at least three independent groups for that stratum;
small strata cannot guarantee complete coverage. The manifest reports missing
status classes. Loading rechecks hashes, labels, and cross-split linkage.

Canonical target identity is syntactic. Logically equivalent expressions with
different AST structures may not be recognized as identical. Assign them the
same family manually. Shared wording templates can also leak linguistic
structure; design additional template-held-out and independently written tests.

The final seed split has 30 training examples, 9 validation examples, and 10
test examples. Every split contains all three statuses. This is a tiny pilot,
not an adequately sized benchmark. Test examples are kept out of optimization
and checkpoint selection.

## Optional model setup and training

The optional backend defaults to `google/flan-t5-small`, using Transformers 4.x
and PyTorch. The core audit, annotation, templates, and evaluation modules do
not need Transformers. No API key or external model service is required.

Use a NEW environment rather than modifying the existing ignored `.venv`:

```powershell
$nlpEnv = Join-Path $env:LOCALAPPDATA ("chess-nlp-envs/pipeline-" + [guid]::NewGuid().ToString("N"))
python -m venv $nlpEnv
$nlpPython = Join-Path $nlpEnv "Scripts/python.exe"
& $nlpPython -m pip install -r requirements.txt -r chess_app/nlp/requirements.txt
```

Pilot training, explicitly acknowledging developer seed data:

```powershell
& $nlpPython -B -m chess_app.nlp train `
  --dataset artifacts/nlp/.archive/pilot-v1/dataset `
  --output artifacts/nlp/flan-pilot-v1 `
  --model google/flan-t5-small --epochs 10 --batch-size 4 `
  --seed 42 --device cpu --allow-seed-data
```

For a dataset made only from approved collected labels, omit
`--allow-seed-data`. The gate inspects example provenance rather than trusting a
user-editable pilot flag. Use `--device cuda` only when the installed PyTorch
build and available hardware support it. No runtime or training-quality
guarantee is implied by these default hyperparameters.

Model downloads are cached beneath the new run's `model-cache/`. You can supply
a local model directory with `--model ... --local-files-only`. Use an immutable
model revision through `--revision` for reproducible pretrained downloads. The
configuration records the requested revision and resolved model commit when
available, dependency versions, dataset hashes, seed, and hyperparameters.

Training details:

1. Input is a fixed task prefix followed by the sentence.
2. Model targets use `TRANSLATED` plus formal rules, or `AMBIGUOUS` /
   `UNSUPPORTED` plus a reason. JSON is used at the public API boundary, not as
   the learning target.
3. The default `--tokenizer-mode native` preserves the pretrained tokenizer and
   embeddings. All 49 starter targets round-trip with this tokenizer. The
   original vocabulary-expansion experiment remains available as
   `--tokenizer-mode grammar`; embeddings grow only if new token IDs require it.
4. Every target must round-trip through the tokenizer into the same parsed
   meaning. Unknown target tokens and excessive sequence lengths fail before
   optimization; targets and sentences are never silently truncated.
5. AdamW updates all model parameters using teacher-forced token loss. Padding
   label positions are masked with `-100`; gradients are clipped to norm 1.
6. Each epoch measures token-weighted teacher-forced validation loss. Free
   generation runs at `--eval-every-epochs` (default 1) and always at the final
   epoch, using the same status, grammar, and behavior evaluation as the CLI.
   Epoch reports include raw text, completion flags, and validation errors.
7. Best checkpoint selection uses validation macro balanced behavior multiplied
   by `(1 - false_acceptance_rate)`, then balanced behavior, status accuracy,
   canonical reference match, and lowest validation token loss. Balanced behavior
   weights forbidden-move recall and allowed-move accuracy equally for each
   supported sentence. When there are no rejection examples, the false-acceptance
   penalty is neutral; rejection quality is then unmeasured. This ordering was
   corrected after the October 24 review; existing checkpoints and experiment
   records were not reselected. There is no test-set checkpoint selection.
8. Final weights are saved under `last/`, and the selected weights under `best/`,
   each with its tokenizer and checkpoint epoch/role metadata. Existing runs are
   never overwritten.

This initial trainer is single-process, without mixed precision, early stopping,
optimizer resume, or grammar-constrained decoding. An interrupted training run
may contain configuration and epoch reports without a final checkpoint. Use a
new directory when retrying; the program does not clean up prior runs.

For a deliberate small training-fit diagnostic, use `python -B -m
chess_app.nlp.sanity --output artifacts/nlp/my-sanity-run` in an environment with
the optional libraries. This separate experiment trains three starter pairs,
checks those same pairs every ten epochs, and stops at exact fit or its epoch
limit. Its evaluation reuses training data by design and must not be reported as
held-out validation accuracy. It also records separate paraphrase diagnostics.
It does not read the original pilot's reserved test split.

## Testing a trained translator

```powershell
& $nlpPython -B -m chess_app.nlp translate "Your pawns cannot capture." `
  --backend seq2seq --checkpoint artifacts/nlp/flan-pilot-v1/best

& $nlpPython -B -m chess_app.nlp evaluate `
  --dataset artifacts/nlp/.archive/pilot-v1/dataset --split test `
  --backend seq2seq --checkpoint artifacts/nlp/flan-pilot-v1/best `
  --output artifacts/nlp/flan-pilot-v1-test.json
```

Checkpoint inference is local-only and deterministic greedy decoding. It checks
the stored pipeline/grammar versions and prompt format, enforces input limits,
requires completed EOS generation, and reparses/types-checks the result. Invalid
outputs become reported failures during evaluation. There is no fallback that
substitutes a different rule or silently treats failure as standard chess.

Important metrics:

| Metric | Interpretation |
| --- | --- |
| Status accuracy | Correct translated/ambiguous/unsupported decision |
| Canonical match | Same canonical reference rules; rejection reasons are ignored |
| Invalid outputs | Generation or contract/grammar parsing failures |
| Executable rate on supported inputs | A usable translated candidate was produced, regardless of correctness |
| False acceptance rate | An ambiguous/unsupported reference received executable rules |
| Fixture accuracy | Agreement with the explicit expected move labels |
| Macro behavior accuracy | Average legal-move agreement per supported sentence across fixture positions |
| Macro balanced behavior accuracy | Per-sentence mean of forbidden-move recall and allowed-move accuracy, then averaged across supported sentences |
| Macro forbidden-move recall | Reference-forbidden moves also forbidden by the prediction |
| Macro allowed-move accuracy | Reference-allowed moves also allowed by the prediction |

For behavioral evaluation, every legal move is checked at each unique fixture
position/SELF perspective against the reference grammar. Missing or invalid
translations receive zero behavior credit, rather than being omitted. Both
allowed and forbidden metrics are needed to expose a candidate that permits or
forbids everything. Reports include per-example details and status confusion.
Agreement on these sampled positions does not prove equivalence over chess.

The template baseline scores 100% on the final developer seed references. This
is a wiring check: the templates and references share developer design. It is
not held-out evidence of broad NLP ability, and it is not a trained-model score.
Use reviewed collected challenges and independently authored tests for that.

## Connecting approved rules to chess training

Save a candidate result with `translate --output ...`, then review its meaning.
Export only after reviewing the complete source sentence:

```powershell
.venv/Scripts/python.exe -B -m chess_app.nlp translate "Your pawns cannot capture." `
  --output artifacts/nlp/my-candidate.json

.venv/Scripts/python.exe -B -m chess_app.nlp export `
  --result artifacts/nlp/my-candidate.json --text "Your pawns cannot capture." `
  --reviewer "Your name" --output artifacts/nlp/my-challenge.grammar

.venv/Scripts/python.exe -B -m chess_app.rl.train `
  --rules-file artifacts/nlp/my-challenge.grammar `
  --timesteps 100000 --output runs/nlp-challenge-training-v1
```

The export writes a new grammar file and companion metadata with source text,
hash, reviewer, and translation. Review attestation is explicit; the CLI cannot
infer semantic correctness. The optional RL dependencies must be installed to
run the existing PPO trainer.

The Python integration is the existing `ChallengeSpec(name, result.grammar)` or
`ChessGame(result.grammar, challenged_color=...)` boundary. No changes to PPO's
observation layout or existing checkpoints are required for supported rules
within the existing size limit.

There are two different learning experiments:

- Supervised translator training learns sentence-to-specification mappings.
- Masked PPO learns which compliant chess moves lead to wins.

First train/evaluate PPO with approved reference grammar. Then compare the same
policy using predicted grammar on matched challenges, positions, colors,
opponents, and seeds. This isolates translation damage from chess weakness.
The action mask enforces the supplied grammar; it cannot detect that the
sentence was mistranslated. Training on one rule does not establish policy
generalization to other rules.

## Software verification and experiment records

Run the dependency-light NLP tests:

```powershell
$nlpTestTemp = Join-Path $env:TEMP ("chess-nlp-tests-" + [guid]::NewGuid().ToString("N"))
.venv/Scripts/python.exe -B -m pytest tests/test_nlp.py -q `
  -p no:cacheprovider --basetemp $nlpTestTemp
```

With the optional libraries, run both test files using `$nlpPython`. The training
test constructs its own tiny random T5 and tokenizer locally, performs a real
optimizer update, saves/reloads the checkpoint, and runs validation without
downloading pretrained weights. It also checks lossless tokenization and limits.

The standard package tests and data-collection tests should continue to pass.
No test suite should write the existing shared pytest cache or reuse a
non-disposable `--basetemp` directory. The `-B` flag prevents modifying ignored
Python bytecode caches.

Verification completed during implementation:

| Check | Result |
| --- | --- |
| `tests` plus `data_collection/tests` in the existing environment | 142 passed, 1 optional NLP training module skipped |
| Optional real-transformer training tests in temporary dependencies | 2 passed |
| Final template baseline against all 49 developer references | 100% status and fixture agreement; 256 fixture evaluations |
| Actual FLAN-T5 tokenizer against all 49 model targets | Lossless parsed targets; longest input 42 tokens, longest target 76 tokens |
| Canonical challenge source file | SHA-256 unchanged from the initial audit |

The optional verification used Transformers 4.57.6 and the existing CPU PyTorch
2.14.1. Optional libraries and tokenizer downloads were placed in new temporary
directories, rather than installed over the ignored existing environment.
These initial software checks did not download or train pretrained FLAN-T5
weights. The transformer test trained a tiny randomly initialized local model
to verify the software path. A subsequent actual pretrained pilot is recorded
in [FLAN_T5_PILOT.md](FLAN_T5_PILOT.md).

Each model experiment should preserve the dataset manifest, run configuration,
epoch reports, training summary, checkpoint, and independently generated test
report. Do not tune repeatedly against the final test set. Compare multiple
training seeds before claiming improvement.

## Next dataset work

1. Review the 134 eligible source sentences and classify language support.
2. Annotate supported ones with rules and distinguishing move fixtures.
3. Preserve unsupported challenges for future language work; do not approximate
   them into weaker supported restrictions.
4. Add independently written phrasings and actor/negation/exception contrasts.
5. Expand the rule families enough that each split measures useful coverage.
6. Build on the successful three-example learning check: train on a broader
   labeled dataset and inspect failures on independent evaluation inputs.
7. Expand the language or model only in response to those measured limitations.

## Primary references

- [OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)
  documents the strict JSON interface used by the optional API backend.
- [GPT-5.6 Terra model page](https://developers.openai.com/api/docs/models/gpt-5.6-terra)
  documents Responses and Structured Outputs support for the launcher's default
  model. Model access depends on the user's API account; no quality result is
  implied by that support.
- [Google FLAN-T5-small model card](https://huggingface.co/google/flan-t5-small)
  describes the pretrained text-to-text model used as the default experiment.
- [Hugging Face translation guide](https://huggingface.co/docs/transformers/tasks/translation)
  explains supervised seq2seq fine-tuning. This project uses its own small
  training loop rather than the Trainer/Datasets stack.
- [PICARD](https://aclanthology.org/2021.emnlp-main.779/)
  is research precedent for parser-constrained generation. Such decoding is a
  possible future extension, not an implemented feature here.
- [MaskablePPO documentation](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html)
  describes the action-mask mechanism used by the existing chess policy.
