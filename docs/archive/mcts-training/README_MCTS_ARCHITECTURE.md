> Historical research record. Commands refer to their original source snapshots,
> not the current training package. See [current training](../../MCTS_TRAINING.md).

# Chess MCTS architecture and learning experiments

This README describes the existing agent and the December 1 research branch.
It does not certify Stockfish-level strength. Read
[the experiment log](MCTS_LEARNING_RESEARCH.md) for measured results and limits.
Current remote jobs, logs, dashboard access and exports are listed in the
[run guide](../../mcts_training/REMOTE_RUNS.md).
The [December 1 verdict](MCTS_RESEARCH_VERDICT_20261201.md) summarizes the
completed training, matched Core controls and failed fresh policy confirmation.

## Selected working architecture

Use the [RM-residual full-Core recipe](../../mcts_training/TRAINING.md): v7
mate-aware policy, frozen pretrained NNUE plus a zero-start independent RM
correction, and MCTS with solver, tree reuse and 256 simulations. Train directly
on all Core training rules without pilot/progression gates. The pretrained
board evaluator stays frozen; only the policy and RM correction learn.
Terminal-actor PPO and alpha-beta remain off. The previous
[frozen-value-only recipe](../../mcts_training/BASELINE.md) remains a baseline control.
The rest of this README also describes historical ablations; their presence
does not enable them in the selected recipe.

The selected architecture combines the project's neural policy and PUCT/MCTS
with a frozen pretrained Stockfish 18 big NNUE evaluator. The reward-machine
controller remains authoritative. Stockfish search is disabled in the helper.

| Component | How it obtains its behavior |
| --- | --- |
| Neural move policy | v7 supervised start, then self-play MCTS visit-target training with teacher replay and an initial-policy KL anchor |
| Board value | Credited pretrained Stockfish NNUE weights, frozen throughout these experiments |
| RM value correction | Zero-start residual; actual completed returns and separately labelled TD/counterfactual transitions; ordinary bypass |
| Auxiliary outcome head | Frozen and unused in the selected recipe; historical experiments trained it on completed-game returns |
| Constraint legality and outcomes | Authoritative symbolic reward machines and full game history |
| Optional ordinary endgame advice | Verified frozen 3/4-piece Syzygy tables; all nonempty challenge grammars skip this filter |

The clearest component result is a matched-value control: identical policy
and MCTS settings with frozen NNUE leaves beat heuristic leaves by 11 wins,
one loss and four draws over 16 games. This is useful external pretrained
capability; its eight-pair uncertainty interval remains wide.

The ordinary MCTS RL pilot completed 32 games and 64 updates. Its frozen
screen scored seven wins/one draw against heuristic MCTS, and two wins/three
losses/three draws against its own initial policy. Hybrid's initially positive
parent screen did not replicate: fresh confirmation returned seven wins,
eight losses and one draw. Neither variant has established an RL policy gain.
The earlier supervised policy remains the reference. A larger teacher fit
improved reserved imitation loss but lost its regular-MCTS playing comparison
against that reference (two wins/nine losses/five draws), so it was rejected.
The completed full-Core diagnostic added direct terminal-return policy
updates, with active actor optimizer samples and policy targets from all 50
training rules in both colors. Matched Core controls did not establish an
overall gain. The ordinary MCTS lead failed fresh confirmation: four wins,
ten losses and two draws against the starting policy over sixteen completed
games. Keep the earlier supervised policy as the reference for both variants.

On the same four mirrored winning endgame cases, the corrected search with
mate-aware policy converted six of eight games; optional tablebase advice
converted eight of eight. This is external finishing capability on a small,
adaptive study suite. Parent FPU converted two of eight and is not adopted.

The selected full training run creates a new output directory and preserves
previous runs. Historical production launchers remain separate; use
`core_policy_training` / `train_core_policy.slurm` for the selected recipe.

Against a separate Stockfish 18 opponent restricted to 1,000 nodes per move,
the early 256-simulation candidates lost every game in their four-game cells.
Larger search and tactical screens have not closed that gap. This architecture
is a supported research direction, not a near-Stockfish model or a reason to
claim the requested full training run will improve strength.

## Playing path

```mermaid
flowchart LR
  S[Board, full legal history, challenge grammar] --> RM[Authoritative reward machines]
  RM --> A[Compliant moves and rule progress]
  A --> P[Neural corrections to heuristic move priors]
  A --> V[Position value evaluator]
  P --> M[PUCT Monte Carlo tree search]
  V --> T[Optional bounded alpha-beta leaf refinement]
  T --> M
  RM -->|Actual terminal returns| M
  M --> C[Selected legal move]
  C --> RM
```

`ChessGame` is authoritative for legality, repetition, ordinary results, and
temporal challenge rules. A search clone copies mutable board/monitor state;
it does not reset deadlines or rule progress. Terminal values use the actual
winner and the player whose position is being evaluated.

Both agent variants use MCTS. The hybrid additionally performs bounded
alpha-beta refinement at selected leaf evaluations. The original production
path uses the project's evaluator. The approved frozen-backbone experiment
uses a separate Stockfish NNUE helper for static leaf values, with Stockfish
search disabled. Stockfish also supplies offline supervision and can act as
an explicitly separate ordinary opponent.

## Existing neural policy

The residual policy combines three encoders: a small board CNN, a grammar byte
CNN, and metadata/RM state features. Spatial features bind each legal move to
its origin and destination squares. Shared move features describe captures,
checks, promotion, attacks, defense, centrality and related basic chess facts.

For allowed move `a`, the policy logits are:

```text
logit(a) = log(heuristic_prior(a)) + 4 * policy_scale * tanh(neural_correction(a))
p(a)     = softmax(logit(a))
```

PUCT explores using these priors and backed-up values. The final decision uses
search visits; it is not simply the network's highest-probability move. Training
uses root noise for exploration; evaluation does not. The common immediate-mate
scan applies equally to heuristic and neural MCTS.

The original value head shares policy features. For v7 checkpoints:

```text
v_learned = tanh(atanh(clamp(v_heuristic)) + value_correction)
v_search  = (1 - blend) * v_heuristic + blend * v_learned
```

`blend = 0` disables learned VALUE use, while neural POLICY can still guide
search. Value training fits the complete learned value even with a zero search
blend. The prediction formula is checkpointed and must not change on resume.

## Earlier independent-value prototypes

The new value tower shares no policy weights. It has:

- A sparse 768-feature piece/color/square linear accumulator, width 128.
- Two color perspectives; the player-to-move accumulator comes first.
- Clipped activations and a separate 32-unit metadata/RM context encoder.
- An optional independent grammar-byte encoder so rule semantics are represented,
  rather than only runtime progress. This is enabled in the second iteration.
- A 64-unit hidden head with either a scalar `tanh` or three WDL logits.

Scalar mode predicts a value directly, or adds a correction to the heuristic's
pre-`tanh` score. The independent residual starts exactly at the heuristic.
WDL mode predicts probabilities and uses `v = P(win) - P(loss)`.

An immutable-weight inference cache holds placement accumulators. When a parent
is cached, the child subtracts removed features and adds new ones. Turn, clocks,
repetition and RM context are always evaluated separately. Captures, promotions,
castling and en passant are tested against full recomputation. Changing weights
invalidates cache use. Checkpoint files contain numeric weights and architecture
settings; existing policy checkpoint formats remain unchanged.

This is a floating-point, NNUE-inspired prototype. It does not load Stockfish's
weights, implement its exact HalfKAv2 feature set, or provide its
quantized/SIMD evaluator. The [official NNUE documentation](https://github.com/official-stockfish/nnue-pytorch/blob/master/docs/nnue.md)
explains those substantially more developed designs. Incremental evaluation is
an efficiency technique, not proof that a model has learned useful chess.

The later distillation prototype adds a full king-relative feature table:
`(own king square, relative piece color/type/square)`, including kings. This
provides 49,152 possible features per perspective, with only the pieces present
active. Training adds a shared piece-square factor to populate rarely seen king
buckets. Export folds that factor into the king table; incremental inference
uses the folded table. A king move changes the corresponding perspective's
feature bucket. The 128-wide evaluator has approximately 6.3 million parameters.
The distillation model also normalizes turn/ownership/castling context to the
actor, and its ordinary value is checked for color-mirror invariance.
This is a simple full-bucket HalfKA-inspired design, not Stockfish's current
compressed implementation.

`value_distillation.py` derives child-position labels from recorded action
scores: `target(child) = -score_proxy(parent_actor_score_cp)`. Normal scores use
`0.9*tanh(cp/400)`; recorded mate scores occupy a separate, distance-sensitive
band above 0.9 so conversion guidance is retained. The negative sign
accounts for the player change. These bounded search-score proxies are not
terminal-outcome probabilities. Validation roots and their scored children
are reserved before any training child is admitted, and terminal children are
excluded because MCTS evaluates them exactly. Data and error metrics remain
explicitly supervised. Outcome RL must be measured separately after this stage.

## Learning and objectives

The shared foundation learns ordinary move distributions and expected values
from Stockfish. Those are supervised search estimates. Vanilla Stockfish cannot
label arbitrary temporal reward-machine objectives; custom challenge outcomes
must come from the authoritative game controller.

Actual RL data consists of MCTS visit targets `pi` and terminal actor-perspective
outcomes `z` in {-1, 0, +1}. Cutoffs retain policy targets where permitted but
never receive invented outcome labels. Curriculum prefixes retain complete
legal history and are distinguished from full-start games.

The baseline joint objective is:

```text
L_RL = CE(pi, p_theta) + (v_theta - z)^2 + optimizer weight decay
```

The experimental anchored objective adds explicit teacher-policy replay and a
trust term `KL(p_initial || p_theta)` on sampled RL positions. Some ablations
freeze shared encoders or the entire policy. Others add teacher-value MSE to
the independent tower. WDL ablations replace scalar outcome MSE with categorical
win/draw/loss cross-entropy. Teacher values remain separate supervision; they
are never described as completed-game rewards. `teacher_refine` chiefly refines
the teacher policy while fitting the independent tower on actual RL outcomes.
The `teacher_value_only` comparator has no outcome/policy RL gradients and is
selected only on reserved teacher imitation, to distinguish supervision from RL.

These are comparisons, not a newly proven default. Exact coefficients, seeds,
source/input hashes, trainable components, updates and checkpoint selection
are recorded by `research_cycle.py`. New replay sampling is equal games, then
uniform sampled positions, without the previous extra terminal-tail mixture.
Whole-game development splits may be stratified by result and starting scope.

## How improvement is established

Prediction accuracy and playing strength are different measurements. Report:

1. Teacher imitation on reserved teacher episodes.
2. Outcome prediction on game-disjoint development games and fresh calibration.
3. Frozen candidate versus its pre-update parent, under matched search budgets.
4. Candidate and parent versus the same heuristic opponent, paired by opening/color.
5. Value-only and policy-only ablations to attribute any gain.
6. Separate ordinary and Core challenge results; independent final Core test
   rules and an ordinary Stockfish ladder only after development selection.

The canonical Core release has training/validation/test challenge splits.
Only training rules provide RL labels. Development rules guide selection;
final test rules must not be repeatedly used to tune this research. Challenge
games begin with the full board and the complete RM history. Some challenges
have provable forced opening losses; quarantine is disclosed rather than
pretending every condition is winnable. Ordinary chess remains a separate scope.

Small screens have wide uncertainty and are not an Elo estimate. Their pair
intervals are diagnostic and not a multiple-comparison-corrected promotion
test. Repeatedly examining development results also makes them adaptive.
A stopped model's original experience is not retrospective held-out evidence
for that model, although a new ablation can reserve whole games from fitting.

## Code and artifacts

| Component | File |
| --- | --- |
| Policy/checkpoints | `chess_app/mcts/network.py` |
| MCTS and hybrid search | `chess_app/mcts/search.py`, `tactical.py` |
| Main RL loop | `chess_app/mcts/extensive.py` |
| Offline teacher | `chess_app/mcts/engine_teacher.py`, `foundation.py` |
| Replay correctness audit | `chess_app/mcts/training_audit.py` |
| Independent evaluator | `chess_app/mcts/accumulator_value.py` |
| Bounded ablation fitting | `chess_app/mcts/research_cycle.py` |
| Frozen research matches | `chess_app/mcts/research_matches.py` |
| King-relative teacher value distillation | `chess_app/mcts/value_distillation.py` |
| Main progression confirmation | `chess_app/mcts/strength_confirmation.py` |

Each experiment creates a new output directory. Existing data and stopped runs
are preserved. Research outputs include configuration/input hashes, audit JSON,
baseline metrics, per-band errors, fit histories/CSV, frozen weights, match
PGNs/JSONL, outcome counts and pair intervals. Neither optimizer updates nor
successful process exits automatically set `playing_strength_validated` true.

Reproduction commands and actual remote job/run identifiers are maintained in
[MCTS_LEARNING_RESEARCH.md](MCTS_LEARNING_RESEARCH.md).

## Approved pretrained backbone experiment

The next experimental architecture replaces ordinary board-value inference with
frozen, pretrained Stockfish 18 big NNUE weights. This is credited pretrained
capability, not a value network trained from scratch by this project. Our neural
policy, PUCT/MCTS, optional project alpha-beta tactical search and reward-machine
controller remain in use. Static leaf queries never ask Stockfish for a move,
PV or search. The external helper's `go`/benchmark entry points are disabled.

`frozen_nnue.py` queries a separately built helper from
`scripts/prepare_frozen_nnue.py`. It uses the big network's raw static output,
normalized to side-to-move centipawns, then maps it monotonically inside terminal
value bounds. Native accumulator caches are reused; Python caches exact FENs.
The external Stockfish source, weights and build retain their upstream credit,
GPLv3 notices and recorded source/network/patch hashes. Existing production
checkpoints and training defaults are unchanged while this route is measured.

NNUE sees ordinary board features. RM legality, historical obligations, failure
and terminal rewards are computed by the project controller. A future rule-aware
value component must be trained and evaluated separately against actual Core
returns; ordinary Stockfish values must not be mislabelled as challenge outcomes.

Policy RL should use our MCTS visit targets with teacher replay and a frozen
parent-policy anchor to limit forgetting. Frozen NNUE receives no optimizer
updates. Learning must be established by frozen candidate-versus-parent playing
comparisons and separate ordinary/Core controls, beyond fitting teacher targets.

`frozen_rl.py` implements the bounded experimental objective:

```
L = CE(MCTS visits, policy)
  + teacher_weight * CE(teacher policy, policy)
  + anchor_weight * KL(frozen initial policy || policy)
  + outcome_weight * MSE(auxiliary student value, actual terminal outcome)
```

Its initial coefficients are experiments, not a validated recipe. Online games
use our MCTS with frozen NNUE leaves and actual RM transitions. An unfinished
game supplies visit targets but no terminal value label. The separate auxiliary
head receives actual outcomes; it has zero search influence until independent
evaluation supports deployment. The frozen NNUE is never in the optimizer.

Each round freezes one policy snapshot across eight worker games, drains the
round, then updates the policy. Teacher-regression patience stops damaging fits;
a separate frozen playing comparison decides whether skill improved. New runs
save JSON/CSV diagnostics, actual trajectories, PGNs and optimizer checkpoints.
Optional tree reuse matches complete controller snapshots and histories, and
counts only new visits in training targets. It is disabled by default.

The research search also has opt-in terminal-proof propagation (MCTS-Solver)
and an implicit minimax estimate kept separate from visit averages. A proof
requires actual controller terminal results and the necessary minimax coverage;
it cannot be inferred from an NNUE score. Production defaults retain stateless,
plain PUCT while these settings are measured. The mate-aware supervised repair
in `policy_distillation.py` uses separate centipawn and mate-distance policy
temperatures, original episode splits and explicit supervised-only attribution.

An optional parent-based first-play value controls the optimism of unvisited
actions. Optional verified Syzygy 3/4-piece advice provides a finishing control
and teacher resource for ordinary positions. These tablebase results are
credited frozen external knowledge, not learned policy strength. Constrained
grammars skip the orthodox move filter entirely. Tablebases do not set MCTS
proof fields or label an RM return: only actual game terminals do that. Parent
and candidate receive identical tablebase access when measuring a policy gain.

Hybrid alpha-beta uses a value-only evaluator callback when available, so leaf
queries avoid computing unused policy logits. Research training and evaluation
share explicit tactical depth/node/time settings and log completed-depth counts.
The original 64-node screen budget could not finish opening depth two; the newer
research default is 256 nodes and 0.05 seconds per tactical call. These are
recorded experimental budgets, not a claim of guaranteed depth on every position.

The online Core schedule retains one-third ordinary games and cycles evenly
through eligible training rules in both colors. Only training rules provide
RL labels; registered validation/test splits remain separate. Read-only match
reports stream completed pairs promptly, while replay insertion remains ordered.

Ordinary frozen screens can use an explicitly configured Stockfish opponent:
Skill Level 20, no strength limiting, one thread, 16 MB hash and fixed nodes.
This is a separate searching executable, used only as an opponent. It does not
provide the agent's moves. The experiment records its identity, node budget and
binary hash; results against a restricted budget are not unrestricted
Stockfish equivalence or a human Elo rating.

The complete Core audit keeps all 50 registered training rules. One validation
rule, CH000189, has a proved opening loss and is quarantined from the derived
playing schedule; nine validation and ten untouched test rules remain. This
opening check does not prove general solvability. Small-Core pilots use three
training rules and two separate validation rules before a full-Core experiment.

## Construct the experimental agent

On the current server, from an allocated node and a source snapshot containing
these modules, this uses the preserved supervised baseline and native helper:

```python
from pathlib import Path
from chess_app.core import ChessGame
from chess_app.mcts.search import SearchConfig
from chess_app.mcts.research_matches import evaluator, RootGuidedMCTSAgent
from chess_app.mcts.frozen_nnue import FrozenNNUEEvaluator

root = Path.home() / "chess-challenge-agent/artifacts/mcts"
policy = root / "mcts-research-20261201-v7/results/mate_policy/policy.pt"
helper = root / "mcts-research-20261201-v5/static-helper/src/stockfish"
priors = evaluator(policy, policy_mode="root", ordinary_actor_context=True)
values = FrozenNNUEEvaluator(priors, helper, scale=400.)
config = SearchConfig(simulations=256, reuse_tree=True, solve_tree=True,
                      minimax_weight=.25)
agent = RootGuidedMCTSAgent(config, values, seed=7)
game = ChessGame("CHALLENGE()", True)
result = agent.search(game)
game.submit_move(result.move)
```

Retain the same complete controller/history as play continues. A Core grammar
replaces `CHALLENGE()` and `True` selects its owner. The hybrid configuration
adds `ab_depth=2, ab_nodes=256, ab_every=16, ab_seconds=.05, ab_weight=.5`.
Optional `EndgameEvaluator(values, verified_tablebase_directory)` supplies the
separately credited ordinary endgame advice. Experimental final policies need
their own frozen playing evidence before replacing the baseline path.

## Root value guidance experiment

An optional root-only proposal blends the neural prior with static scores of
its actual legal children:

```text
P_root(a) = softmax((1 - w) * log(P_policy(a)) + w * child_value(a) / temperature)
```

Children are isolated controller clones. Actual terminal returns take priority;
other child scores use the frozen NNUE from the current actor's perspective.
The helper supplies static values, and our MCTS still selects the move. This
can concentrate a limited simulation budget on stronger candidate moves while
retaining neural-policy influence. It is a hypothesis until measured.

`--nnue-prior-weight` defaults to zero. `--nnue-prior-temperature` defaults to
0.1. Playing screens accept a matched `--nnue-prior-weights 0 .5` grid; policy
weights, opponent and simulation budget stay fixed. Parent policies inherit
the same proposal setting unless `--parent-nnue-prior-weight` overrides it for
an explicit component ablation. Non-root inference is unchanged.

## Quiescence tactical option

The hybrid can select `--ab-mode quiescence` instead of full-width iterative
alpha-beta. It follows compliant captures/promotions, searches all check
evasions and evaluates other leaves with the configured value callback. Actual
controller terminals override static values. A checked frontier cannot stand
pat; unfinished iterations preserve the previous completed estimate. This
targets the tactical horizon problem described in [Stockfish's search source](https://raw.githubusercontent.com/official-stockfish/Stockfish/sf_18/src/search.cpp).

Node/time limits cover the whole call. `--ab-depth` limits forcing depth in this
mode, not a full-width chess depth. Quiescence calls, completed calls and quiet
frontiers have distinct counters. Neither a stand-pat estimate nor an extended
value sets a MCTS-Solver proof. The option remains experimental while teacher
proxy diagnostics and frozen playing comparisons are measured.

## Pure MCTS check extensions

`--extend-checks` optionally lets the same MCTS simulation continue through a
new checked leaf before backing up a static evaluation. The initial estimate
at a checked node is neutral; terminal returns retain their actual value.
Extension stops at a nonchecked leaf, a terminal, the depth cap or the move
deadline. It invokes no alpha-beta routine and counts additional expansions
separately from root simulations. Controller clones keep complete RM history.
The default remains disabled while frozen games measure the change.

## Policy retention and stronger teacher rollouts

`teacher_rollout generate` collects ordinary-chess Stockfish self-play labels
with eight independent workers, top-four MultiPV and saved complete histories.
Whole episodes receive a split. Clock-independent board/mirror groups occur
only once, and all boards in an earlier supplied teacher manifest are excluded
so a previously trained checkpoint cannot contaminate the new holdout.
The target is a teacher search estimate, not an RL game reward.

`teacher_rollout fit` trains the policy with cross entropy only. Its auxiliary
value head stays frozen. Checkpoint selection uses new reserved policy KL,
subject to an explicit regression bound on the old reserved teacher corpus.
Only later frozen playing matches can justify using the resulting policy.

Online `frozen_rl` additionally accepts `--trainable heads` or `context`.
The latter updates grammar/context encoders and output heads while retaining
board, spatial-move and shared features. `--value-head-only-grad` detaches the
auxiliary critic's input features for terminal-outcome regression. Policy visit
and teacher losses still update the selected policy parameters. This prevents
an unused critic from changing the policy encoder through its value loss.
These options change optimization scope; they do not establish a playing gain.

The experimental `--ab-mode full-quiescence` retains full-width alpha-beta
plies, then extends its leaves with up to six forcing plies. Both searches
share the same total node/time budget. If a leaf cannot complete a forcing
iteration, the outer iteration is discarded and the previous completed
full-width value survives. Diagnostics distinguish full-width depth from the
number of forcing calls and completed forcing iterations. It supplies an
estimate to MCTS and cannot create a terminal proof.

## Direct terminal-return policy update

An optional actor objective lets actual full-game outcomes update the deployed
move policy, alongside MCTS visit distillation. The existing auxiliary outcome
head remains separate. With `--neural-exploration 0.1`, the collector conditions
on a frozen MCTS move proposal `e` and samples from:

```text
mu_theta(a | state, e) = 0.9 * indicator(a == e) + 0.1 * pi_theta(a | state)
advantage             = actual_terminal_return - frozen_search_state_baseline
ratio                 = mu_theta(played_action) / recorded_behavior_probability
L_actor               = -mean(min(ratio * advantage,
                                 clip(ratio, 0.8, 1.2) * advantage))
```

The proposal and state baseline are fixed for that collected trajectory. MCTS
is not differentiated. Samples record the played action, expert proposal,
mixture, exact behavior probability and actor-perspective baseline. A solved
MCTS root or sole legal move keeps its selected action and has no actor update.
Optional ordinary tablebase finishing positions with at most four pieces also
keep the MCTS proposal; exploration does not override that finishing stage.
The clipped surrogate follows [PPO](https://arxiv.org/abs/1707.06347), applied to
this project's conditional expert/actor mixture. This is a game-balanced fresh
state surrogate, not a claim of exact differentiation through the full search.

`--policy-outcome-weight 0.5` adds this term to the teacher/visit/anchor losses.
Only completed games from the current frozen collection round supply actor
samples. Older replay can still supply visit/value targets; it cannot silently
become on-policy actor data. Truncated games receive no terminal actor label.
Incomplete-game exclusion can bias the observed completion distribution, so
completion coverage remains visible. Evaluation uses MCTS without this neural
exploration mixture. Improvement still requires frozen playing comparisons.

Core evaluation constrains the candidate alone. A raw score against an
unconstrained parent cannot by itself measure learning. Initial and trained
policies must face the same frozen opponents in the same challenged role,
with matched colors, seeds and budgets. `initial_policy_control` repeats that
control while checking preserved source and resource hashes. Ordinary parent
matches have no constraint and remain equal-role comparisons.

`terminal_policy_label_positions` counts collected eligible positions;
`terminal_policy_observations` counts optimizer samples, including resampling.
`active_terminal_policy_observations` additionally requires a nonzero advantage
whose surrogate is not clipped flat. `policy_outcome_rl_verified` requires such
active observations and optimizer updates; it is not a playing-strength flag.
