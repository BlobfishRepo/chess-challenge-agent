# Run the Core pipeline independently

The maintained pipeline is **check → full-Core training → ordinary/Core
evaluation → figure/CSV export**. A configuration file supplies machine paths;
no NetID, password or personal environment path is built into this interface.
It uses the existing recipe, not a new architecture or automatic parameter sweep.

## One-time setup

Use Linux on a GPU machine, or a Linux Slurm cluster. Windows can view the
dashboard through SSH; use Linux/WSL for run/submit. Obtain repository access,
then clone the additive integration branch until it is merged:

```bash
git clone --branch mcts-training-clean-main https://github.com/BlobfishRepo/chess-challenge-agent.git
cd chess-challenge-agent
```

Use a Python 3.11 environment with CUDA-enabled PyTorch for GPU training.
If you already have a suitable environment, activate it. For a fresh checkout
without an existing `.venv` environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r chess_app/mcts_training/requirements.txt -r chess_app/mcts_training/requirements-plots.txt
```

The runtime check below verifies CUDA. If it is unavailable, use your cluster's
working CUDA/PyTorch environment rather than replacing a working installation.
The pipeline itself does not install drivers or modify environments.

Get the **v7 policy, matching teacher corpus, and complete static NNUE helper
directory** from the project owner. Follow the layout in
[training_assets/README.md](../../training_assets/README.md). These external
inputs are not part of Git; a clone alone is insufficient. Core's registered
constraint dataset is already in the repository.

```bash
cp configs/mcts_training/core.example.json configs/mcts_training/partner.local.json
```

Edit `partner.local.json` once. Paths are relative to `project_root`, which in
the example resolves to the repository root. Set `inputs.policy`, `inputs.corpus`
and `inputs.nnue` to the files you received. Set the Slurm account/partition if
you use a different cluster. Local configuration and training assets are ignored.

The default configuration selects all 50 Core training rules, both colors,
one-third ordinary chess, eight workers, 72 hours, frozen NNUE, the zero-start
RM residual and post-training evaluation. Only plain MCTS is selected.
`training.rounds` is a second upper bound; stopping at either budget is expected.

## Submit on Slurm

On a login node, first check paths and hashes without requiring a visible GPU:

```bash
python -B -m chess_app.mcts_training.pipeline --config configs/mcts_training/partner.local.json check --files-only
python -B -m chess_app.mcts_training.pipeline --config configs/mcts_training/partner.local.json submit
```

Submission creates a new run directory, snapshots committed source and registry
data, records the input hashes and submits one job. The allocation runs the full
runtime preflight before collecting games: it loads the checkpoint/corpus, checks
Core splits, queries the static helper and verifies CUDA/plot dependencies.
The job requests one GPU and 32 GB; no CPU-count option is sent to Slurm.
The configured 75-hour allocation covers 72-hour training plus two one-hour
evaluation stages and export overhead. If you change the training budget, set
Slurm time accordingly; the pipeline does not infer scheduler policy limits.

The command prints the **job ID** and exact **run directory**. Use those actual
values to inspect `squeue` and follow `RUN_DIRECTORY/logs/pipeline-JOB_ID.log`.
Do not type the placeholder words literally. Empty or invalid submission output
is an error even when the local Slurm wrapper returns exit code zero; inspect
`squeue --user="$USER"` before trying again.

## Run on a standalone GPU machine

Run this in `tmux` or another persistent terminal:

```bash
python -B -m chess_app.mcts_training.pipeline --config configs/mcts_training/partner.local.json run
```

It executes the same preflight, trainer, evaluations and exports without Slurm.
Output appears in the terminal and `RUN_DIRECTORY/logs/pipeline-local.log`.
The Slurm fields are unused. Setting `training.device` to `cpu` is supported
for diagnostics, but is not equivalent to the intended GPU training allocation.

## Observe and collect results

Replace `/absolute/path/to/RUN_DIRECTORY` with the printed container path:

```bash
python -B -m chess_app.mcts_training.pipeline dashboard --run /absolute/path/to/RUN_DIRECTORY --port 8780
```

On your own computer, tunnel to the **same host** running that command:

```bash
ssh -N -o ExitOnForwardFailure=yes -L 18780:127.0.0.1:8780 YOUR_NETID@YOUR_SERVER
```

Open http://localhost:18780. The dashboard is read-only and needs its terminal
to remain open; it is separate from the training process. The current project's
existing dashboard is not restarted or repointed by these commands.

| Output inside the run container | Contents |
| --- | --- |
| `config.json`, `launch.json`, `source/` | Resolved configuration, hashes, source commit/snapshot, job ID |
| `logs/` | Combined pipeline output and runtime preflight |
| `online-core-rm-policy/` | Progress, losses, coverage, games and checkpoint pairs |
| `online-core-rm-policy/screen-standard/` | Ordinary retention comparisons |
| `online-core-rm-policy/screen-core/` | Same-role initial/final Core validation comparisons |
| `online-core-rm-policy/figures/` | PNG/SVG/PDF plots and CSV/provenance exports |

Evaluation records initial/final agents with matched resources. Core rule
satisfaction, challenge wins, failures and unresolved cutoffs remain distinct.
Training loss and successful completion are not playing-strength claims.

Ctrl+C requests cooperative stopping for a local run. On Slurm, send
`scancel --signal=USR1 --batch ACTUAL_JOB_ID`. A cooperative stop saves final
weights and skips the playing stages; plots are exported only when measurements
exist. Existing outputs are never reused or overwritten by this interface.
The checkpoints are not complete replay/RNG resume snapshots: this interface
starts independent runs, not seamless continuations of an interrupted run.

No command here launches another run unless you choose `run` or `submit`.
Your partner's new run is separate from the ongoing job 1545194.
