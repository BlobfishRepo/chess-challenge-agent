# Training branch cleanup

The cleanup separates the current Core training package from the existing
application. No remote training source or run output is changed.

## Layout and migration

| Before | After |
| --- | --- |
| Training-specific changes inside `chess_app/mcts` | `chess_app/mcts_training` |
| Branch-added tests scattered through `tests` | `tests/mcts_training` |
| Current launch/build scripts in `scripts` | `scripts/mcts_training` |
| Multiple competing top-level training guides | [One index](../MCTS_TRAINING.md), with current guides in this directory |
| Historical plans and research notes | `docs/archive/mcts-training` |
| Recorded research evidence | [evidence](evidence/README.md) |

The selected recipe and checkpoint formats are retained. Dependencies needed
by its entry points are kept, including helper modules with historical names.
Standalone foundation, pilot/pipeline, extra teacher, value-distillation and
tactical-audit programs that are not in that dependency graph are removed from
the branch's maintained surface. Superseded branch-only submission scripts and
their standalone tests are retired with them.

The exact path mapping, retained module/test lists and removed branch paths are
recorded in [cleanup-manifest.json](cleanup-manifest.json). The original source
is commit `404fa0c`; local safety branch
`safety/mcts-before-cleanup-404fa0c` also preserves it. Historical commands should
be run from their original commit/snapshot, not from the new package.

Current documentation and scripts use the `chess_app.mcts_training` namespace.
Existing remote source snapshots, including job 1545194's `853bccf` snapshot,
continue to use `chess_app.mcts`. No snapshot is hot-patched by this cleanup.

## Files preserved

Files already present in main retain main's exact contents in the integration
branch. In particular, application MCTS, NLP, registry data and existing tests
are not replaced by the training branch's versions. The existing Core release
is read as input; this cleanup does not rewrite it.

Ignored directories, checkpoints, generated games, environments, credentials,
and local experiment directories are preserved. The only local artifact deletion
explicitly approved was these five dated review ZIPs directly under
`artifacts/mcts` (40,352,146 bytes combined):

- `full-games-value-1342078-presentation-v2.zip`
- `hybrid-league-20261121-v2-review.zip`
- `hybrid-rl-20261121-v1-review.zip`
- `mvp-search-lab-20261120-review.zip`
- `progress-visuals-20261121-v1.zip`

The local benchmark JSON, untracked README, `experiments/`, untracked helper
scripts and all run directories remain in place. They are not included in the
integration commit merely to make the working tree appear clean.

## Merge preparation

The integration branch is based on the refreshed `origin/main`, not on the
older main ancestor of the training branch. It contains only the new package,
new scripts, new tests and new documentation/evidence paths. The verification
script compares Git object IDs for every main file and fails if any is changed
or missing:

```bash
python -B scripts/mcts_training/check_main_preserved.py --base origin/main
```

The local cleanup branch still has its historical ancestry. Use the prepared
additive integration branch for review/merging; do not merge the old training
branch directly. Main itself is not modified by preparing that branch.
