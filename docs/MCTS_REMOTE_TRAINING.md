# Train MCTS on a remote Linux GPU server

For extensive training of the existing heuristic-value parent with dashboards
and paper figures, see [MCTS_TRAINING_VISUALS.md](MCTS_TRAINING_VISUALS.md).

Branch: `mcts-remote-training`. Run commands from the repository root.
This branch contains the MCTS code, tests and an approximately 8 MB bootstrap:
the refined neural checkpoint, teacher replay, its position index, and the
original validation split. Previous local experiments and the Windows CUDA
runtime/Stockfish executable are not required to continue training.

The refined checkpoint is a research candidate. It uses learned move guidance
and fixed heuristic position values (`policy_scale=0.5`, `value_scale=0`).
Continuing it without `--learn-value` preserves that architecture. To train a
full neural value head from an existing run, use the
[policy-and-value instructions](MCTS_POLICY_VALUE_TRAINING.md). Reward-machine states are encoded
for the policy, simulated exactly by MCTS, and adjudicated by the game controller.
The source evaluation found promising direct results but incomplete full-game
and challenge readiness; extensive training does not establish playing strength.

## Clone or update

New checkout (use your normal GitHub authentication if the repository is private):

```bash
git clone --branch mcts-remote-training --single-branch https://github.com/BlobfishRepo/chess-challenge-agent.git
cd chess-challenge-agent
```

For an existing clean checkout:

```bash
git fetch origin
git switch --track origin/mcts-remote-training
git pull --ff-only
```

If the local branch already exists, use `git switch mcts-remote-training` instead
of `git switch --track`. Preserve any server-local changes before switching.

## Environment

Use Python 3.11 or newer. On a fresh checkout:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r chess_app/mcts/requirements.txt
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

If the CUDA check fails, install the GPU build appropriate to the server using
the [official PyTorch installation selector](https://pytorch.org/get-started/locally/),
then repeat the check. Do not copy the Windows virtual environment or its
`PYTHONPATH` CUDA workaround to Linux. A server image that already provides
CUDA-enabled PyTorch can use that environment directly.

Verify the checkout and transferred bootstrap before starting a long run:

```bash
python -B -m pytest tests/test_mcts.py tests/test_mcts_knowledge.py tests/test_mcts_short_tasks.py tests/test_mcts_engine_teacher.py tests/test_mcts_remote.py tests/test_mcts_value_learning.py -q -p no:cacheprovider --basetemp "$(mktemp -d)/pytest"
bash scripts/train_mcts_remote.sh artifacts/mcts/remote-smoke \
  --iterations 1 --games-per-iteration 2 --curriculum mates \
  --simulations 8 --epochs 1 --max-plies 4 --max-game-seconds 30
```

The smoke run tests GPU optimization, CPU search, checkpoint loading and teacher
replay. Its two mate-in-one games do not measure chess strength. Use a fresh
output directory for every run; existing outputs are refused.

## Longer training

Inside `tmux` (or the server's persistent job mechanism), with the environment active:

```bash
bash scripts/train_mcts_remote.sh artifacts/mcts/remote-long-v1
```

Defaults attempt 320 full games in 10 iterations, with 64 simulations per move,
400 plies and a 180-second soft limit per game. The game limits alone permit
roughly 16 hours of collection, plus optimization/validation and search overruns;
actual duration depends heavily on the CPU and completed-game lengths.
The GPU trains the network; sequential CPU MCTS generates the games. Multiple
GPUs and parallel game workers are not implemented by this launcher.

Every iteration saves a checkpoint and report. Inspect `iteration-*.json`,
`experience.jsonl` and `summary.json` for completed versus truncated games.
Unfinished self-play episodes supply no fabricated win/loss/draw labels;
teacher replay can still produce optimizer updates, so updates alone do not
prove useful new self-play experience. Reserved teacher samples never train.

Use environment variables `PYTHON_BIN`, `MCTS_DEVICE` and `MCTS_INFERENCE_DEVICE`
to select an interpreter/devices. Additional trainer flags follow the output
directory, for example `--iterations 20 --games-per-iteration 64`.

## Resume and validate

Resume into a new output directory. The teacher path is explicitly overridden
so metadata from a different machine cannot send training to a Windows path:

```bash
bash scripts/train_mcts_remote.sh artifacts/mcts/remote-long-v2 \
  --resume artifacts/mcts/remote-long-v1/final.pt \
  --suite artifacts/mcts/remote-long-v1/positions.json
```

For a stopped run use an existing `iteration-*.pt` or `interrupted.pt` instead.
Weights/optimizer restore when present; experience replay and RNG restart.
The bundled initial checkpoint contains selected weights without an optimizer.

```bash
python -B -m chess_app.mcts validate \
  --agent neural --model artifacts/mcts/remote-long-v1/final.pt \
  --suite artifacts/mcts/remote-long-v1/positions.json --device cpu \
  --simulations 64 --games 40 --max-plies 400 --max-game-seconds 180 \
  --challenge no_queen --challenge capture_within_20 --challenge pawn_then_knight \
  --output artifacts/mcts/remote-long-v1/validation.json
```

Compare against heuristic MCTS with the same seeds, simulations and limits.
No training command automatically deploys or promotes its checkpoint.

## Generate more offline teacher data

Self-play above needs no Stockfish installation. To generate a larger offline
corpus, install a native Linux Stockfish executable from its official source
and provide its path. The transferred manifest retains the exact-RM supervision:

```bash
python -B -m chess_app.mcts.engine_teacher \
  --engine /path/to/linux/stockfish --output artifacts/mcts/remote-corpus-v2 \
  --suite artifacts/mcts/remote-bootstrap-v1/positions.json \
  --rm-corpus artifacts/mcts/remote-bootstrap-v1/teacher.npz \
  --rm-manifest artifacts/mcts/remote-bootstrap-v1/teacher-manifest.json \
  --positions 16384 --nodes 120000 --threads 4
```

This creates a new corpus, preserving reserved-board priority. Ordinary engine
labels apply only to standard chess; exact-RM labels remain separate. To pretrain
on it use `python -m chess_app.mcts.pretrain --help`, with the new corpus/suite,
`--engine-residual --device cuda --patience 12`, and a new output directory.
Avoid repeatedly reusing old validation results to claim independent strength.

## Push later code updates

On the development machine, stage only intended files, then:

```bash
git switch mcts-remote-training
git add <specific-changed-files>
git commit -m "Describe the training change"
git push origin mcts-remote-training
```

On the server, stop training before changing the code it imports, then use
`git pull --ff-only`. Keep newly generated checkpoints/data in your chosen
artifact storage; the initial bootstrap is the small, intentionally selected
bundle in Git. Existing experiments are not staged wholesale.
