# Core MCTS training

Use the [training index](../../docs/MCTS_TRAINING.md) and
[current recipe](../../docs/mcts_training/TRAINING.md).
For a fresh machine, use the [partner quickstart](../../docs/mcts_training/PARTNER_QUICKSTART.md)
and `python -B -m chess_app.mcts_training.pipeline --help`.

This package isolates the training branch's behavior from `chess_app.mcts`,
which stays identical to main. Its selected entry points are:

```bash
python -B -m chess_app.mcts_training.core_policy_training --help
python -B -m chess_app.mcts_training.research_matches --help
python -B -m chess_app.mcts_training.research_reporting --help
python -B -m chess_app.mcts_training.core_value_audit --help
```

The full-Core Slurm launcher is
[`scripts/mcts_training/train_core_policy.slurm`](../../scripts/mcts_training/train_core_policy.slurm).
Submit from the repository root, with the existing verified policy, teacher
corpus and static NNUE helper available. The recipe, training limits and output
formats are unchanged by the namespace migration.

The selected search uses MCTS-Solver, exact-history/RM-state tree reuse and
256 new simulations per move. Policy updates use self-play visits, teacher
replay and an initial-policy KL anchor. Completed returns and separately labelled
TD/counterfactual transitions train the independent RM residual. NNUE is frozen.
Alpha-beta, check extensions and other research options are off in this recipe.

Modules with historical names remain where current entry points depend on their
helpers. They do not enable retired pilot pipelines or change the selected flags.
Standalone retired experiments remain reproducible from the pre-cleanup commit
listed in the cleanup record. They are not maintained entry points here.

Checkpoints contain tensor state dictionaries rather than pickled model objects;
the isolated loader retains the same model formats. Existing immutable remote
snapshots retain their old module paths and must not be overwritten.

Run the package's tests from the repository root:

```bash
python -B -m pytest tests/mcts_training -q -p no:cacheprovider
```

Install dependencies in an environment of your choice using `requirements.txt`;
plot exports additionally need `requirements-plots.txt`. Do not recreate an
existing environment or replace a working CUDA installation during cleanup.
