> Historical research record. Commands refer to their original source snapshots,
> not the current training package. See [current training](../../MCTS_TRAINING.md).

# Run the complete gated training sequence

The revised opt-in strategy is documented in
[FOUNDATION_RL_TRAINING.md](FOUNDATION_RL_TRAINING.md). Use its
`--strategy=foundation-rl --teacher-engine=...` command after the stopped
November 30 pilot. The default strategy and settings below preserve the older
experiment for reproducibility.

Submit once from the remote repository root. Both variants progress through:

1. CUDA preflight.
2. Ordinary-chess pilots, four active hours / 256 training attempts each.
3. Small-Core pilots, the same limits, only after **both** ordinary pilots qualify.
4. Full Core for both variants, only after **both** small-Core pilots qualify.
   Each arm has up to 72 cumulative active hours, split across four allocations
   of 22 + 22 + 22 + 6 active hours. Queue time is additional.

Each scope starts fresh from the common tracked bootstrap. The pilots are
diagnostic experiments, not pretraining whose weights transfer into Core.
Full-Core allocation slices resume their own arm's model, optimizer, replay,
value blend, RNG, monitoring and elapsed budget. MCTS and hybrid never resume
each other's state. The scheduler can run the two arms concurrently if account
limits permit; the scopes remain ordered. An account node limit can serialize
the two arms automatically.

## One remote submission command

Finish any older job importing the live checkout before pulling this update.
Then:

```bash
cd ~/chess-challenge-agent
git pull --ff-only origin mcts-remote-training
bash scripts/submit_learning_pipeline.sh --account=root --partition=unlimited
```

The launcher prints every job ID and the pipeline manifest path. It also starts
one dashboard in the background on **port 8772 of this login host**. No training
process depends on the SSH session remaining open. Use `--port=8773` if 8772 is
already occupied; the launcher refuses to replace an existing dashboard.
It prints an SSH forwarding command with the submission host's fully qualified
name, using local port 18775; choose a different local port if it is occupied.
The existing GPU Python environment is used by default. Set `PYTHON_BIN` if its
path differs on your server. `PIPELINE_PYTHON` can separately select the launcher,
supervisor and dashboard interpreter; it defaults to the same environment.

The launcher snapshots the committed code, scripts, tests, registry release and
bootstrap into a new timestamped pipeline directory. Jobs run against that
snapshot, so later changes to the original checkout cannot change the running
experiment or invalidate its continuation source hashes. Tracked local changes
must be committed or preserved before submission; untracked files and existing
run artifacts are left alone. No canonical registry entries are rewritten.

## Open the same dashboard whenever you check back

From a terminal **on your PC**, open an SSH tunnel to the same login host used
for submission. Replace `YOUR_LOGIN_HOST` with your working SSH hostname:

```powershell
ssh -N -L 8772:127.0.0.1:8772 jb2154@YOUR_LOGIN_HOST
```

Open http://localhost:8772. The dashboard shows the whole stage/job table, queue
reasons when Slurm commands are available, failures, and each arm's latest
training graphs and gate reasons. Links open the complete dashboard for any
earlier stage. It follows the transition into small Core and full Core without
changing the run path or restarting the dashboard. It refreshes every 15 seconds
and binds only to loopback. GPU jobs continue when the browser or tunnel closes.

The dashboard process survives an ordinary logout. If the login host reboots,
restart the dashboard using the saved pipeline directory (training still belongs
to Slurm). Replace the path below with the directory printed at submission:

```bash
cd /absolute/path/to/learning-sequence-DATE-ID/source
"$HOME/chess-five-gpu-env-20261119/bin/python" -B -m chess_app.mcts.pipeline_reporting \
  --pipeline .. --serve --port 8772
```

The source snapshot has no `.git` directory of its own. GPU preflight skips the
checkout-only Git archive integration test there; actual CUDA tests must pass.
Preflight tests use temporary ports and build their reviewed challenge fixture
from the tracked registry; they do not require a free dashboard port or old
experiment directories on the compute node.

If preflight fails, its actual error is in `logs/preflight-JOB_ID.log` under the
printed pipeline directory. The wrapper's Slurm exit code `3` means that the
stage failed; inspect that log before retrying. Cancelled descendants have not
started training. Pull a correction and submit a new sequence; existing source
snapshots preserve the code from their original submission. If the previous
dashboard still occupies port 8772, submit with `--port=8773` and forward that port
when opening the new dashboard.

## Qualification, stopping and full-Core settings

Slurm `afterok` dependencies enforce the ordering. The stage wrapper also verifies
the saved RL and learning-evidence flags; an exit code of zero alone cannot
promote a pilot. A pilot must show actual learned-value self-play and two adequate
playing checks improving over the initial model. Health failures, missing
coverage, errors or failed qualification stop advancement. Pending descendants
are cancelled; the other arm can finish the same pilot stage. External scheduler
failures also block dependent jobs and appear on the dashboard through Slurm
accounting. If a node kills the wrapper before cleanup, Slurm may leave descendants
pending with an unsatisfiable dependency; they cannot start. Use the cancellation
command below to clear this pipeline's remaining jobs.

Normal loss/strength early stopping in full Core preserves the endpoint, selected
best model and reports. Its remaining slices are marked skipped, rather than
resetting the stopping counters. The other arm can continue. A full-Core health
failure such as a closed value gate blocks further slices instead of spending
the remaining budget blindly. Finishing or early stopping is not proof of strong
chess; inspect the saved playing evidence and `best_iteration`.

All stages use eight game workers, eight games per frozen round, 128 requested
simulations, a two-second soft move limit, and at most 16 optimizer steps per
round. On this cluster, do not request `--cpus-per-task`: its submission wrapper
rejects explicit CPU counts and reports that CPUs are not limited. Eight game
workers and two parent threads remain configured in the trainer.
The `heuristic-residual-outcome-rl-v1` recipe learns an outcome-trained
correction to the heuristic value, retains 128 completed games per condition,
and mixes uniformly spaced positions with the final 32 plies for value replay.
Fixed development and calibration measurements still use uniform positions.
Pilots use the recipe in
[LEARNING_PILOTS.md](LEARNING_PILOTS.md). Full Core uses the registered training
split plus ordinary chess, a derived opening audit, four initial value-development
games per validation condition, and sixteen calibration games per training
condition every 256 training attempts. All scopes require twelve completed games
per condition and both colors, with four tries per slot; incomplete slots need
not make an otherwise adequately covered check unusable. Accuracy gates remain unchanged.
Because full Core covers many more conditions,
full-Core calibration gets a three-hour slice and the continuously closed gate
guard is 512 training attempts. Both arms have separate fresh seeds for training,
fixed development, playing checks, calibration and final evaluation.

Validation and test challenges never supply training labels. Audit-proven forced
opening losses are quarantined only in the derived train/development schedule.
The Core test split and Stockfish ladder are not run automatically by this
training sequence; keep them for evaluation after model selection.

If submission fails, inspect `logs/submission-STAGE.json` under the printed
pipeline directory. The launcher records both output channels because this
cluster's `sbatch` wrapper can report a rejection on stderr while exiting zero.
When a reply omits the job ID, the launcher checks the queue once for its unique
submission comment; it never automatically submits a replacement. Unverified
or ambiguous replies stop submission and cancel only previously verified jobs
in this pipeline. Inherited `SBATCH_*` defaults are removed for submissions;
use the launcher's explicit account and partition options.

Each training allocation retains its own JSON, PGNs, checkpoints, CSV and
PNG/PDF/SVG exports. Full-Core continuation copies compact history so its plots
remain continuous. The pipeline manifest, per-stage status files, and log files
are all under the printed pipeline directory. Close the dashboard independently
of training. To stop **the whole sequence**, use its manifest or directory:

```bash
cd ~/chess-challenge-agent
"$HOME/chess-five-gpu-env-20261119/bin/python" -B -m chess_app.mcts.learning_pipeline cancel \
  --pipeline /absolute/path/to/learning-sequence-DATE-ID
```

This targets only the job IDs recorded in that pipeline. Cancelling a single
allocation gracefully can allow its continuation to start, so use the whole
sequence command when your intent is to stop training.
