# Five-challenge results for Monday, November 23, 2026

Target: run remotely before Thursday evening, November 19 (Eastern time).
The completed pilot is reviewed in [FIVE_CHALLENGE_PILOT_RESULTS.md](FIVE_CHALLENGE_PILOT_RESULTS.md).
For its time-budgeted follow-up, see [FIVE_CHALLENGE_DAY_RUN.md](FIVE_CHALLENGE_DAY_RUN.md).
Use the updated `mcts-remote-training` branch, or extract a versioned ZIP in a
new directory. Do not merge `main` into the MCTS branch: its newer data is
already imported here, and `main` removes the MCTS implementation.

## Push locally, then pull on the server

The branch must include the experiment code, approval records and fixed task
file. When publishing an update, committing only tracked modifications can
omit newly added files. Stage the explicit code/data paths below, inspect the
staged diff, then commit and push. Existing experiment directories, ZIP bundles,
local environments and credentials are outside this staging list.

From the local repository:

```bash
git status --short --branch
git add -- .gitattributes chess_app/grammar/evaluator.py chess_app/grammar/validator.py
git add -- chess_app/mcts/search.py chess_app/mcts/short_tasks.py chess_app/mcts/train.py
git add -- chess_app/mcts/five_challenge.py chess_app/mcts/five_challenge_report.py
git add -- scripts/train_mcts_five_challenges.sh scripts/package_mcts_five_challenges.py
git add -- tests/test_mcts_five_challenge.py docs/FIVE_CHALLENGE_EXPERIMENT.md
git add -- data artifacts/datasets
git add -- artifacts/mcts/five-challenges-20261118-v1/data-v4/tasks.json
git diff --cached --stat
git commit -m "Train five approved MCTS challenges with learning diagnostics"
git push origin mcts-remote-training
```

On the server, from its repository checkout:

```bash
git fetch origin
git switch mcts-remote-training
git pull --ff-only origin mcts-remote-training
```

The parent checkpoint is already tracked at
`artifacts/mcts/remote-bootstrap-v1/final.pt`. The launcher now discovers the
repository's fixed tasks and parent automatically; there is no need to recreate
the ZIP layout. It also accepts explicit `TASKS` and `PARENT` overrides.
The ZIP is an alternative transport, not a requirement when using Git.

The existing v2 bundle combines its MCTS code snapshot, GitHub data commit
`b983d77a3a78d78ba7935ee89401158b2deba777`, five approved grammar labels,
fixed synthetic task splits, and the preserved `remote-bootstrap-v1` parent.
It includes no credentials or local Python environment. The manifest hashes
every bundled file. Work in a fresh extraction directory.

## Start on a Linux server

When using Git, skip extraction. For the earlier standalone bundle, transfer
`remote-bundle-v2.zip` to the server, then extract it to a new directory:

```bash
unzip remote-bundle-v2.zip -d chess-five-20261118
cd chess-five-20261118
```

Requires Python 3.11 or later. From the repository or extracted bundle directory:

**For the GPU server run, use CUDA-enabled PyTorch, not the CPU-only fallback
commands below.** The earlier quota failure concerns disk space, not GPU memory.
Prefer an existing server-provided GPU Python environment, or create a new
environment on the server's documented scratch/project filesystem if the home
quota is too small. Use `--no-cache-dir` for installs. Select the PyTorch CUDA
wheel using the actual GPU and driver information rather than downloading an
arbitrary newest CUDA runtime. Inspect these on the allocated GPU node:

```bash
nvidia-smi
printf 'SCRATCH=%s\n' "$SCRATCH"
```

Once the GPU environment is installed and activated, verify it on that node:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(), 'CUDA is unavailable in this environment/allocation'; print(torch.cuda.get_device_name(0))"
```

Then launch GPU optimization and neural inference explicitly (the launcher otherwise defaults to CPU):

```bash
MCTS_DEVICE=cuda bash scripts/train_mcts_five_challenges.sh artifacts/mcts/five-challenge-gpu-v1
```

With `MCTS_DEVICE=cuda`, optimization, neural-network calls inside MCTS,
policy probes and final neural-policy evaluation all use CUDA. There are no
forced CPU model copies in this runner. Chess move generation, exact reward
machines, heuristic features/opponent and tree bookkeeping remain on CPU.
Search is still sequential, with one neural position per call; this change does
not implement parallel games or batched leaf inference, or establish a speedup.
GPU utilization will vary across phases. `MCTS_INFERENCE_DEVICE=cpu` is an
explicit optional override for benchmarking a split-device configuration.
The log and `protocol.json` record devices, PyTorch/CUDA versions and GPU name;
each step JSON includes self-play, optimization and probe wall times. CUDA is
synchronized around optimization timing. Requested CUDA fails early if unavailable.

On Rutgers iLab1-4/rLab servers, an ordinary shell may report no NVIDIA devices
because GPU access requires Slurm. The documented short check is:

```bash
srun -G 1 nvidia-smi
```

An unset `SCRATCH` variable does not establish which shared storage is available.
Rutgers also provides `/common/system/venv/python311/bin/python` (and other
supported Python versions) with preinstalled packages. Inspect the existing
environment before downloading a separate CUDA stack:

```bash
/common/system/venv/python311/bin/python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

Do not install packages into that shared environment. If it contains all required
dependencies, use its Python via `PYTHON_BIN`; otherwise choose a separate
environment or dependency directory on verified available storage. Rutgers
documents a 3 GB `/tmp` limit: a quota failure can therefore concern temporary
downloads rather than the environment's home directory. Set `TMPDIR` to a new,
verified writable directory with sufficient space before retrying a large
install. Both the final install destination and temporary directory need space.
See the [Rutgers GPU scheduler instructions](https://resources.cs.rutgers.edu/docs/scheduler-for-gpu-jobs/)
and [Rutgers Python/environment guidance](https://resources.cs.rutgers.edu/docs/using-python-on-cs-linux-machines/).

### Complete Rutgers GPU commands

After pulling the branch, reuse the preset CUDA installation through a **new**
private environment. This avoids downloading another NVIDIA runtime. The setup
script checks the preset Torch build before creating the environment, references
its packages read-only through a `.pth` file, and installs missing training/plotting
dependencies in the private environment. It refuses an existing destination.
The shared environment can change when administrators update it; runtime versions
are recorded for the experiment. This path still needs space for missing packages
and output checkpoints. Do not install into the shared environment itself.

```bash
cd ~/chess-challenge-agent
git fetch origin
git switch mcts-remote-training
git pull --ff-only origin mcts-remote-training

bash scripts/setup_mcts_rutgers_python.sh "$HOME/chess-five-gpu-env-20261119"
source "$HOME/chess-five-gpu-env-20261119/bin/activate"
export PYTHON_BIN="$VIRTUAL_ENV/bin/python"

srun -G 1 --mem=4G --time=00:05:00 \
  "$PYTHON_BIN" -B -c "import torch, chess, gymnasium, numpy, matplotlib; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"

# Run actual GPU inference/parity/optimizer checks on the allocated GPU.
srun -G 1 --mem=4G --time=00:05:00 \
  "$PYTHON_BIN" -B -m pytest -p no:cacheprovider tests/test_mcts_five_challenge.py -q

mkdir -p logs
export MCTS_OUTPUT="artifacts/mcts/five-challenge-gpu-$(date -u +%Y%m%dT%H%M%SZ)"
JOB_ID=$(sbatch --parsable scripts/train_mcts_five_challenges_gpu.slurm)
printf 'Job: %s\nResults: %s\nLog: logs/chess-five-gpu-%s.log\n' "$JOB_ID" "$MCTS_OUTPUT" "$JOB_ID"
squeue -u "$USER"
tail -F "logs/chess-five-gpu-$JOB_ID.log"
```

`Ctrl+C` stops following the log; the batch job continues after terminal/SSH
disconnect. A queued job may not have a log yet. Defaults run three seeds in
sequence on one GPU. For a first complete seed sooner, export
`MCTS_SEEDS=2026111801` before submission; unset it for the three-seed run.
The Slurm script requests 12 hours, not a guaranteed completion time or queue wait.
The current Rutgers submission wrapper rejects explicit CPU counts, so omit
`--cpus-per-task` and `-c` from both `srun` and `sbatch`. `MCTS_THREADS=2`
controls the trainer's PyTorch thread count without requesting scheduler CPUs.
After completion, results are at `$MCTS_OUTPUT/seed-2026111801/plots/final/`
and `$MCTS_OUTPUT/combined-results/`, including PDFs and CSV data.
The installed job can run without Internet access after setup and Git pull;
Slurm allocation and access to shared filesystem packages are still required.

The following environment setup is the **CPU-only fallback** used by the local
pilot. Skip its CPU torch install when preparing the GPU server environment:

```bash
python3 -m venv "$HOME/chess-five-20261118-env"
source "$HOME/chess-five-20261118-env/bin/activate"
python -m pip install --no-cache-dir "torch==2.14.1+cpu" --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-cache-dir -r chess_app/mcts/requirements.txt -r chess_app/mcts/requirements-plots.txt
python -B -m pytest -p no:cacheprovider tests/test_mcts_five_challenge.py -q
```

Install CPU PyTorch first. A plain Linux `pip install torch` can pull large
NVIDIA runtime packages even though this launcher defaults to CPU. The explicit
CPU build matches the local pilot and satisfies the general torch requirement,
so the second install command does not need CUDA packages. `--no-cache-dir`
avoids keeping a second download copy in the user's pip cache.

If a prior install failed with `Disk quota exceeded` while downloading NVIDIA
packages, keep the activated environment and clear pip's cache, then repeat the
two install commands above:

```bash
python -m pip cache info
python -m pip cache purge
```

The purge removes pip's cached downloads and wheels, not installed packages or
project data. If installation still exceeds quota, inspect `quota -s`
and the environment's filesystem allocation before moving the environment to a
server-provided scratch path. Do not delete datasets, checkpoints or unrelated
environments to make room.

The current branch runs **three optimization seeds**, each with 24 proof-distillation
rounds and 16 self-play rounds of 10 attempted games. This keeps 160 attempted
self-play games per seed while recording more optimization checkpoints. The
older v2 ZIP retains its original 8 × 20 schedule and earlier plots; use Git
for the new curves. Small-network optimization
and neural inference can use CUDA with `MCTS_DEVICE=cuda` if the environment has
CUDA PyTorch; sequential tree/rule logic remains on CPU. CPU remains supported.
Request 8 GB RAM; omit CPU-count scheduler flags on Rutgers. The defaults conservatively allow about eight
hours of game budgets across three seeds, plus search overruns, probes and
optimization; reserve 12 hours. A local pilot is a timing diagnostic, not a
server throughput guarantee.

On Slurm, after activating the environment:

For the intended GPU run, request a GPU as well as setting `MCTS_DEVICE=cuda`:

```bash
mkdir -p logs
sbatch --job-name=chess-five-gpu -G 1 --mem=8G --time=12:00:00 \
  --chdir="$PWD" --output="logs/chess-five-gpu-%j.log" \
  --wrap="MCTS_DEVICE=cuda PYTHON_BIN='$PYTHON_BIN' bash scripts/train_mcts_five_challenges.sh artifacts/mcts/five-challenge-gpu-v1"
```

Supply the server's GPU partition/account flags if its scheduler requires them.
Run the CUDA verification inside the GPU allocation; a login node may not expose
the compute node's GPU. The CPU-only alternative is:

```bash
mkdir -p logs
sbatch --job-name=chess-five --mem=8G --time=12:00:00 \
  --chdir="$PWD" --output="logs/chess-five-%j.log" \
  --wrap="PYTHON_BIN='$VIRTUAL_ENV/bin/python' bash scripts/train_mcts_five_challenges.sh artifacts/mcts/five-challenge-remote-v1"
```

Or run detached without Slurm:

```bash
mkdir -p logs
nohup bash scripts/train_mcts_five_challenges.sh artifacts/mcts/five-challenge-remote-v1 \
  > "logs/chess-five-$(date -u +%Y%m%dT%H%M%SZ).log" 2>&1 < /dev/null &
```

Every output directory must be new. Repeat runs need another output name.
For an initial single-seed run, prefix the launcher with
`MCTS_SEEDS=2026111801`. To reduce the budget, set `MCTS_ITERATIONS=4` and
`MCTS_GAMES=10`. Do not compare different budgets as equivalent experiments.

On Windows, use Git Bash with the appropriate `PYTHON_BIN`. If plotting is
installed in a separate Python environment, `PLOT_PYTHON_BIN` can select it;
otherwise plotting uses the training interpreter. Both repository and ZIP
layouts are discovered automatically.

## Watch progress and retrieve results

### Live dashboard on your PC

The reporting server supports the five-challenge `protocol.json` / `step-NNNN.json`
format. Pulling this viewer update does not require restarting the training job.
In a **second remote terminal on the host you will forward** (for example ilab4):

```bash
cd ~/chess-challenge-agent
git pull --ff-only origin mcts-remote-training
source "$HOME/chess-five-gpu-env-20261119/bin/activate"

# Pick the newest GPU run; verify the printed path is your current job.
RUN_DIR=$(ls -td artifacts/mcts/five-challenge-gpu-* | head -n 1)
printf 'Watching: %s\n' "$RUN_DIR"
python -B -m chess_app.mcts.reporting --run "$RUN_DIR" --serve --port 8765
```

Pass the collection directory to follow the most recently started seed
automatically. Pass its `seed-2026111801` subdirectory to pin that seed instead.
The viewer needs no GPU allocation, Torch or plotting libraries; it only reads
small JSON reports. Newest partially written reports are retried on refresh.
Graphs poll every 15 seconds and advance after each completed optimization round.
During a ten-game self-play round the curves wait for its round report; the job
log still shows each game as it finishes. Final comparisons appear after evaluation.

Forward remote port 8765 in VS Code's Ports panel, or run this in a separate
terminal **on your PC**, using your normal SSH connection options:

```bash
ssh -N -L 8765:127.0.0.1:8765 jb2154@ilab4.cs.rutgers.edu
```

Open `http://localhost:8765` on your PC. The viewer binds only to server loopback.
Ctrl+C stops the viewer or tunnel without stopping the independent Slurm job.
The live page includes policy loss, fixed training/development witness error,
five challenge probability curves, witness agreement, search Q, game completion,
terminal return, phase times and final parent comparisons. Value learning remains
disabled, and missing returns/Q values are never replaced with zero.

Each optimization round writes a new `step-NNNN.json` and checkpoint. Self-play
episodes are flushed to `experience.jsonl`. After each seed, final plots are
exported automatically as PNG, SVG and PDF with CSV data and a readable report:

```text
artifacts/mcts/five-challenge-remote-v1/
  seed-2026111801/summary.json
  seed-2026111801/plots/final/index.html
  seed-2026111801/plots/final/RESULTS.md
  seed-2026111801/plots/final/training_loss.pdf
  seed-2026111801/plots/final/policy_learning.pdf
  seed-2026111801/plots/final/challenge_learning.pdf
  seed-2026111801/plots/final/episode_learning.pdf
  seed-2026111801/plots/final/selfplay_returns.pdf
  seed-2026111801/plots/final/search_q.pdf
  seed-2026111801/plots/final/parent_vs_trained.pdf
  seed-2026111801/plots/final/mcts_parent_vs_trained.pdf
  combined-results/RESULTS.md
  combined-results/learning_across_seeds.pdf
  combined-results/challenge_learning_across_seeds.pdf
```

View curves during an active run by exporting to another **new** directory:

```bash
python -B -m chess_app.mcts.five_challenge_report \
  --run artifacts/mcts/five-challenge-remote-v1/seed-2026111801 \
  --output artifacts/mcts/five-challenge-remote-v1/progress-export-01
```

If interrupted, completed round checkpoints and reports survive. The launcher
does not silently resume or overwrite a run. A completed seed remains usable
even if a later seed fails. Copy the complete output directory back, including
JSON evidence, to interpret the figures correctly.

`challenge_learning` plots the network's probability assigned to a proven
winning first move for each challenge, on the same development positions after
every optimization round. Its horizontal axis counts actual optimizer updates.
This is a smoother measurement than top-move accuracy, but it is **not a win
rate**. `episode_learning` shows individual completed-game returns and a trailing
window over 10 attempts, with completion fraction shown separately. Cutoffs have
no invented return. Combined challenge curves show means and across-seed
standard deviations, not confidence intervals. More varied curves are useful
only when they reflect recorded measurements; flat or worsening curves remain
valid results.

## What is being learned

The policy continues from the preserved refined policy checkpoint. First it
learns exact three-ply winning plans, verified against **every** defender reply
using the authoritative challenge controller. It then learns MCTS visit policies
from completed self-play games while retaining only these five challenges'
training-proof replay. No old standard-chess teacher corpus enters this run.
Unfinished games supply no fabricated outcomes or policy targets.

The five human-approved challenges are:

| Challenge | Annotation | Rule |
| --- | --- | --- |
| CH000050 | AN000503 | No king moves except castling |
| CH000003-0001 | AN000553 | Pieces cannot land on the a-file |
| CH000064 | AN000515 | Every second SELF move uses the previously moved piece |
| CH000060 | AN000514 | A player's consecutive moves cannot repeat the same vector |
| CH000199 | AN000605 | SELF cannot move leftward in its own board orientation |

The frozen dataset contains 24 training, 8 development and 8 final-test tasks
per challenge: **120 / 40 / 40** task roots (42 / 13 / 15 source families).
All roots require multi-turn plans;
none has an immediate legal challenge-winning move. Four-piece source positions
and their witnessed continuation boards are separated by symmetry/source family
across splits. New self-play episodes entering a reserved board group are
discarded. Colors are unbalanced: train 64 white / 56 black, development
10 white / 30 black, test 36 white / 4 black. Both policies use the same task
colors; broad color-independent conclusions are unsupported. These are generated
endgame positions, not games recovered from the source videos.

Checkpoint selection uses fixed development proven-move negative log likelihood.
The final test is opened only after that selection. The frozen initial parent
and selected policy play the same test tasks against the same fixed
heuristic-MCTS defender, first with no candidate search and then with MCTS
enabled at matching simulation budgets. The comparisons are reported separately.
Report every optimization
seed; do not choose a seed using final-test results.

The known first move is a **proven witness**, not an exhaustive list of all
winning alternatives. Agreement can therefore undercount winning play. The
separate actual-game outcomes are necessary alongside the imitation metrics.
Exact action masks enforce compliance for both initial and trained policies;
zero violations alone does not mean the neural network learned the rules.

## Q values and TD learning

There is **no TD Q-learning update** in this experiment. The inherited checkpoint
has `value_scale=0`, so position evaluation remains a fixed heuristic. The policy
head is updated by gradient descent; a falling displayed value MSE would not
establish neural value learning here.

MCTS updates search-edge `Q(s,a) = W(s,a) / N(s,a)` as simulations back up leaf
evaluations or exact terminal returns, alternating signs between players. Those
statistics reset at every search. The Q plot uses the same five development
positions, seeds, simulation budgets and root-player perspective at each
checkpoint. Unvisited actions have missing Q, not a fabricated zero estimate.
This is a **search-Q diagnostic**, not a learned Q network or a Bellman/TD loss.

Evidence of learning requires lower fixed-set policy error and better held-out
decisions or completed-game performance relative to the frozen parent. A rising
Q curve, falling training loss, or an MCTS mate scan by itself is insufficient.
If those checks do not improve, report that result; do not call the agent stronger.

These results cover a small constrained-endgame pilot, not full starting-position
chess, all collected challenges, Elo, or reliable broad challenge mastery.
