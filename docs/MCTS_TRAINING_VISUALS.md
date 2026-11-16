# Extensive heuristic-value policy training and paper figures

The launcher now also enables fixed policy validation and checkpoint matches.
See [MCTS_RESEARCH_PROTOCOL.md](MCTS_RESEARCH_PROTOCOL.md) for the evaluation
schedule, additional compute budget and three-seed experiment submission.

Continue the original parent on the server:
`artifacts/mcts/overnight-all-1284655/final.pt`. The neural move policy keeps
learning; position values stay fully heuristic. The launcher refuses learned
or blended value checkpoints. No original checkpoint or training data is changed.

## Server submission

From the repository root on `mcts-remote-training`:

```bash
git pull --ff-only
.venv/bin/python -m pip install --no-cache-dir -r chess_app/mcts/requirements-plots.txt
sbatch -G 1 --mem=8G --time=6-00:00:00 \
  --signal=B:INT@120 --job-name=mcts-heuristic \
  --chdir="$PWD" --output="mcts-heuristic-%j.log" \
  --wrap='exec env PYTHONUNBUFFERED=1 PYTHON_BIN="$PWD/.venv/bin/python" \
  bash scripts/train_mcts_heuristic_remote.sh \
  artifacts/mcts/overnight-all-1284655 \
  "artifacts/mcts/extensive-heuristic-${SLURM_JOB_ID}"'
```

This targets **100 iterations x 22 games = 2,200 additional attempts** across all
ten presets plus standard chess, with 200 attempts per preset if all iterations
finish. Six days is the allocation cap, not an expected runtime. Server training
continues after disconnecting your laptop. Existing comparison jobs are separate;
submitting this command does not cancel them.

Defaults: 64 simulations, depth 64, four epochs, batch 128, learning rate 0.0001,
50,000 replay positions, 400-ply/300-second episode limits, two PyTorch threads,
CUDA optimization and inference, seed 2026111602. Policy weights and optimizer
history restore; replay and RNG restart. Teacher replay is retained. Cutoffs do
not supply invented draw labels.

The log must say `Value evaluator: heuristic; value learning disabled`. This
refers to the position evaluator; the neural move policy still trains. Use the
actual submitted job number to locate its `mcts-heuristic-<number>.log`.

For a short GPU execution check instead, append `--checkpoint-eval-every 0 --iterations 1
--games-per-iteration 2 --curriculum mates --simulations 8 --epochs 1
--max-plies 4` inside the quoted command. This is not full-game strength validation.

## Saved figures

Each completed iteration creates `plots/iteration-0001/`, etc. This contains:

- `overview.png` at 300 dpi, vector `overview.svg` and `overview.pdf`.
- `index.html`, a standalone dashboard with no external network dependencies.
- `iterations.csv`, `episodes.csv`, `challenges.csv`, and `metrics.json`.
- `manifest.json` with input SHA256 hashes and rendering version, and `CAPTIONS.md`.

`plots/final/` additionally has individual figures in PNG/SVG/PDF: `policy`,
`value`, `mates`, `completion`, `targets`, `challenges`, and `runtime`. SVG keeps
editable text; PDF embeds TrueType fonts. Download this folder through your remote
file explorer and open `index.html` locally. Use the individual PDF/SVG figures
in the paper and CSV for independent analysis.

Snapshots are create-only. Plotting happens after saving the iteration checkpoint;
export failures are logged without discarding it. Checkpoints are also saved
every iteration and on a handled training interrupt.

## Live dashboard

In a second server terminal, use your usual virtual environment:

```bash
python -B -m chess_app.mcts.reporting --run PATH_TO_YOUR_RUN --serve --port 8765
```

Replace `PATH_TO_YOUR_RUN` with the directory created by the new training job.
This viewer needs neither a GPU nor Matplotlib. Forward port 8765 in your remote
IDE's Ports panel, then open `http://localhost:8765` on your PC. With ordinary SSH,
add `-L 8765:127.0.0.1:8765` to your existing SSH connection command. The viewer
binds only to server loopback. It polls every 15 seconds, with new data after each
completed iteration rather than every ply or optimizer step. A partially written
newest report is skipped until complete. Ctrl+C stops only this viewer.

## Export existing runs or evaluation figures

No GPU or checkpoint loading is needed. Choose a new output directory:

```bash
python -B -m chess_app.mcts.reporting \
  --run artifacts/mcts/overnight-all-1284655 \
  --output "artifacts/mcts/parent-figures-$(date -u +%Y%m%dT%H%M%SZ)"
```

Legacy missing KL, phase timing or evaluator metadata remains missing. An
unidentified evaluator is labelled unknown. The new launcher records its mode.
Add `--evaluation PATH_TO_COMPARISON_JSON` to include external `compare`/`validate`
match summaries as an evaluation outcome figure and CSV. Wins, draws, losses and
cutoffs remain separate; errors are recorded in CSV. A cancelled job's incomplete
terminal log is not substituted for a complete evaluation report.

## Interpretation for a paper

- **Policy cross-entropy and KL (nats):** fit to MCTS/teacher move targets,
  position-weighted across epochs. KL removes target entropy from cross-entropy.
  These are training metrics, not held-out move accuracy.
- **Fixed heuristic value MSE:** error against training value targets. The
  heuristic is fixed; changes reflect changing data, not a value head learning.
- **Mate accuracy:** the same synthetic mate-in-one development split is reused.
  Flat 100% means retention of that skill, not general chess improvement.
- **Completion/challenges:** terminal games versus cutoffs. Completion includes
  RM failures, so the dashboard also reports RM losses against the challenged
  side and termination reasons. Completion is not challenge success.
- **Target balance:** actual self-play position labels +1/0/-1, excluding teacher
  estimates and unfinished episodes. These are not match win rates.
- **Phase time:** self-play, optimization, and mate-diagnostic time per iteration;
  this is not GPU utilization and excludes some preparation overhead.

Raw iteration means have no smoothing or invented error bands. Policy losses
combine retained teacher data and changing self-play replay, so a falling loss
does not establish stronger chess. New position-weighted aggregation differs from
older mean-of-minibatch-means aggregation. Record training seeds, checkpoint/hash,
code revision, suite, teacher data, search budget, limits and devices. Use
independent training seeds and independent paired-color matches before making
reproducibility or uncertainty claims. Plotting does not promote checkpoints.
