# Progressive fine-tuning audit

The current pipeline can compose registry datasets, shuffle rows deterministically, select checkpoints, and record manifests. It cannot directly run cumulative curriculum: `train()` always initializes a pretrained model, `fit_model()` creates a fresh AdamW optimizer, uses no scheduler, saves model/tokenizer only, and has no resume interface or optimizer/RNG state. A staged runner and explicit checkpoint initialization are required.

Recommended stages:

1. Fundamentals: atomic actor, piece-role, event, polarity, spatial and numeric targets.
2. Cumulative fundamentals + two/three-predicate composition and contrastive families.
3. Cumulative prior data + temporal, history, quantified and board-state targets.
4. Cumulative full expanded distribution + Generic Core training.

Keep 25–40% replay from earlier tiers in later-stage batches (or use a weighted sampler) and evaluate a frozen per-tier validation suite after every stage. Select on a declared macro of Generic Core, Core NLP, and tier validations; never use Core test. Store stage dataset IDs/hashes, sampling weights, seed, parent checkpoint hash, optimizer/scheduler policy, update count and validation reports.

Control: train from the same pretrained revision on the identical union, fully shuffled, with approximately the same number of examples seen and optimizer updates as all curriculum stages combined. A second warm-start shuffled control can separate checkpoint continuation from ordering. Curriculum is beneficial only if it exceeds controls on both active validations and retains earlier-tier accuracy.

Initial budget: 4 stages, 3 seeds if feasible, early pilot at one seed. Resetting optimizer per stage is simpler but confounds curriculum; preferred implementation persists optimizer and scheduler state and reports exact update budgets.

