# External training inputs

The selected pipeline needs these existing inputs; a fresh clone does not
contain them. Copy them from the project owner into this layout, or set their
absolute paths in your configuration:

```text
training_assets/
  v7/policy.pt
  v7/teacher.npz
  nnue/                  complete static-helper source/build directory
    Copying.txt
    AUTHORS
    src/stockfish
    ... source and pinned .nnue files ...
```

The reference policy/corpus are from
`artifacts/mcts/mcts-research-20261201-v7/results/mate_policy/` on the original
server. The helper directory is
`artifacts/mcts/mcts-research-20261201-v5/static-helper/`. Share that complete
directory with its source, networks, provenance and license notices, rather
than the executable alone. The helper executable must run on the destination
machine; rebuild from that source when the existing binary is incompatible.

This is the project's patched **static-only NNUE helper**. An ordinary Stockfish
binary does not implement `frozen_eval` and cannot substitute for it. To prepare
a new source tree from pristine official sf_18 sources and its matching binary,
use `scripts/mcts_training/prepare_frozen_nnue.py --help` and preserve the
generated provenance. Build on a compute allocation, not a busy login node.

Do not transfer accounts, passwords or virtual environments. Files placed here
are ignored to avoid committing weights/binaries accidentally. The pipeline
records input SHA256 hashes and verifies them again before training.
