# Chess NLP Dataset Viewer

A standalone, read-only developer tool for exploring the centralized NLP registry, dataset membership, FLAN-T5 predictions, and schematic Reward Machine structure. It does not modify registry files, dataset releases, checkpoints, or the existing chess web application.

## Setup

Use the repository's existing Python environment. Install the optional NLP dependencies if they are not already present:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r chess_app\nlp\requirements.txt
cd dataset_viewer\frontend
npm.cmd install
```

## Launch

From the repository root:

```powershell
.\dataset_viewer\launch.ps1
```

The script prefers API port `8010` and Vite port `5174`, waits for both services, and opens the browser. If either default port is occupied, it automatically selects the next available local port and prints the selected URL. Keep the terminal open and press Ctrl+C to stop both processes. Logs are written under the ignored `dataset_viewer/logs/` directory.

Model checkpoints are optional: registry and dataset browsing work without one.
Inference and evaluation become available when a compatible checkpoint is
present under `artifacts/nlp`.

Options:

```powershell
.\dataset_viewer\launch.ps1 -NoBrowser
.\dataset_viewer\launch.ps1 -ApiPort 8011 -FrontendPort 5175
```

Custom ports are passed through to both servers and the Vite API proxy automatically. An explicitly requested port fails clearly if it is occupied; only the defaults use automatic fallback.

## Features

- One-row-per-challenge registry table with sorting and configurable columns.
- Numeric challenge/family search, including values without leading zeroes.
- Full-text search across canonical wording and variants.
- Dataset, split, coverage, review, membership, and model-performance filters.
- Persistent, resizable master-detail workspace with independent table and detail scrolling.
- Challenge-level ground-truth grammar shown once, with explicit disagreement reporting when active annotations differ.
- Compact selectable wording variants for inference input, with annotation provenance and history available on demand.
- Restricted discovery of compatible FLAN-T5-small/base checkpoints under `artifacts/nlp`, grouped by experiment folder.
- CUDA is selected by default when PyTorch reports a compatible device; CPU remains available as a manual fallback.
- Cached single-example inference using `Seq2SeqTranslator.inspect()`.
- Grammar-constrained decoding is enabled by default for single and batch inference; the checkbox can opt out to baseline generation.
- Local dataset drafts can select approved registry examples by challenge or individual wording, then publish immutable training releases or Baseline/Target collections.
- Training composition preview combines multiple published releases by stable DS ID and emits a reproducible CLI command after deduplication and leakage checks.
- Asynchronous selected/filtered challenge evaluation with syntax, exact-match, and latency metrics.
- Results persisted separately under ignored `dataset_viewer/results/`; registry data is never changed.
- Side-by-side ground-truth and prediction Reward Machine schematics.
- Actionable catalog errors: dataset, checkpoint, backend-health, and CUDA requests load independently and cannot silently erase one another.

## Architecture

`backend/registry_service.py` is the read boundary around the registry. It builds small in-memory indexes over the JSONL snapshot and produces challenge-centric view models. Future editing endpoints should call the existing `chess_app.registry.operations`, bulk-import, and approval APIs through this boundary rather than writing JSONL directly.

`backend/checkpoints.py` restricts checkpoint discovery to `artifacts/nlp`, validates checkpoint metadata, and caches loaded translators by checkpoint and device. Batch work is serialized through a worker so a local model is not invoked concurrently.

`backend/reward_adapter.py` parses, validates, and compiles grammar through the production modules. Its diagrams are explicitly schematic: the production machines have procedural transitions and runtime obligation/deadline collections, so the viewer does not claim to enumerate a complete event graph.

The React frontend uses no grid or graph dependency. The table is native HTML and Reward Machine diagrams are native SVG.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q dataset_viewer\tests
cd dataset_viewer\frontend
npm.cmd run typecheck
npm.cmd run build
```

## Modular dataset workflow

Open **Dataset management** below the inference panels. Create a Training release or Evaluation collection draft, select challenges in the main table, and add them to the draft. With a challenge open, eligible canonical wordings and paraphrases can be toggled individually. Only active, parser-valid, explicitly human-approved `EX` records are eligible. Publishing is explicit and immutable; revise a published dataset by creating a new draft and release. Training drafts support deterministic root-grouped train/validation/test, train/validation, or training-only assignment, with counts previewed before publication.

The dataset browser lists Core (DS000008) under **Chess Agent Training** and
DS000001–DS000007 under **Historical**. **Parser Training** is empty until a
parser release is published. New training releases from the viewer default to
that category unless tagged `agent-training` or `historical`. Published
evaluation collections have a separate filter when present.

Training-only parser releases can be combined with a separate parser validation
release. Replace the placeholders with IDs from the registry:

```powershell
.\.venv\Scripts\python.exe -m chess_app.nlp train `
  --dataset-id <parser-training-release-id> `
  --validation-dataset-id <parser-validation-release-id> `
  --output artifacts\nlp\moves-vs-plies
```

Evaluate a checkpoint against a published Baseline or Target collection independently:

```powershell
.\.venv\Scripts\python.exe -m chess_app.nlp evaluate-collection `
  --collection <evaluation-collection-id> --checkpoint artifacts\nlp\moves-vs-plies\best `
  --device cuda --output baseline-evaluation.json
```

Add `--unconstrained-decoding` for the baseline decoder. Evaluation refuses collections that overlap training sources recorded by a modular checkpoint. Baseline and Target are development benchmarks: they never enter gradient updates or automatic checkpoint selection, but developers may inspect their results when planning later runs. Create a separate evaluation collection when an untouched final test set is required.

## Limitations

- Exact grammar equality is not semantic-equivalence proof.
- Batch execution currently loops through inputs on one worker; it reuses the loaded model but does not tensor-batch generation.
- Performance filters use locally persisted viewer results and remain variant/checkpoint-specific in stored records. The challenge-level filter matches a challenge when any evaluated variant has the selected result for the selected checkpoint.
- Diagrams summarize implemented rule control states; they are not exhaustive chess-event transition graphs.
- Registry refresh currently occurs when the API starts. Restart after external registry changes.

