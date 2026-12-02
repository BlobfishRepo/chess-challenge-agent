> Historical research record. Commands refer to their original source snapshots,
> not the current training package. See [current training](../../MCTS_TRAINING.md).

# MCTS learning research

This work investigates the stopped December 1 foundation/RL experiment. It is
an experimental audit and ablation harness, not a proven recipe for strong chess.
The canonical Core dataset and old run outputs are preserved.

**Current architecture decision:** use [v7 policy + frozen NNUE + learned RM residual](../../mcts_training/TRAINING.md)
with MCTS for direct full-Core training. Pilot/progression gates do not block that
run. The experiments below remain the evidence record; choosing a full run does
not change their outcomes or establish playing improvement in advance.

## Questions being tested

The first ordinary playing check scored 40.625% against the pre-RL checkpoint
and 21.875% against heuristic MCTS (16 games in each cell). Its combined score
fell from 53.125% to 31.25%. The learned value failed calibration. These small
development matches establish neither an Elo nor a precise lasting regression.

The current hypotheses are distribution mismatch between late curriculum
positions and full-board evaluation, destructive shared-feature updates, and
loss of teacher policy knowledge. The audit first reconstructs every saved
history, actor and terminal label. Incorrect labels must be fixed before tuning.

The bounded offline experiment compares:

| Variant | Trainable parts | Extra supervision |
| --- | --- | --- |
| `joint_uniform` | Existing entire network | Terminal outcomes and search visits |
| `heads_uniform` | Existing policy/value output heads | Same RL data |
| `anchored_heads` | Existing output heads | Teacher policy replay and initial-policy KL anchor |
| `sparse_outcomes` | Policy head and independent accumulator value tower | Same policy anchors; terminal outcomes for value |
| `sparse_mixed` | Same independent architecture | Also teacher value estimates, explicitly supervised |

Every variant begins from the same pre-RL checkpoint. Sampling is equal games,
then uniformly spaced positions, without the old extra terminal-tail mixture.
Whole trajectories are assigned to stable train/development splits. Shared
opening boards may overlap: this is not an unseen-position claim. Existing
calibration games are reported only after checkpoint selection. They never
supply optimization labels. Fresh matches are required after offline fitting.

## Independent accumulator evaluator

`accumulator_value.py` implements an experimental, floating-point, piece-square
network inspired by NNUE. Two 128-dimensional placement accumulators encode
both color perspectives. Their clipped outputs, ordered by the player to move,
join a separate 32-dimensional metadata/RM context encoder and a 64-unit value
head. Its output is `tanh`, with terminal targets in [-1, 1]. It shares no policy
encoder weights, so value optimization cannot change policy features.

The inference cache updates a cached parent placement by subtracting removed
piece features and adding new features. Placement caching never caches turn,
clocks or reward-machine context. Captures, en passant, castling and promotions
are checked against full recomputation. A cache rejects changed or training-mode
weights. This is not Stockfish's HalfKAv2 architecture, quantized implementation,
or pretrained network. It must earn search use through measurements.

## Reproduce the bounded offline experiment

Use a fresh output directory on an allocated compute node:

```bash
python -B -m chess_app.mcts.research_cycle \
  --run /absolute/path/to/stopped/standard-mcts-01 \
  --corpus /absolute/path/to/foundation/teacher/teacher.npz \
  --output /absolute/path/to/NEW/experiment \
  --device cuda --updates 384
```

Outputs include the replay audit, initial/stopped-checkpoint baselines, per-band
value errors, policy KL, reserved teacher imitation, optimizer histories, CSV,
and selected experimental checkpoints. Early/middle/late and last-32 metrics
are equal-game development means. None is labelled as playing strength.

## Primary references

- [Official Stockfish NNUE documentation](https://github.com/official-stockfish/nnue-pytorch/blob/master/docs/nnue.md): sparse accumulators, incremental updates, perspective handling, quantization and king-relative features.
- [AlphaZero paper](https://arxiv.org/abs/1712.01815): MCTS visit-policy and outcome-value learning. Its training scale greatly exceeds the small experiments in this repository; its results are not evidence for this implementation.

Experiment results and the validated deployment architecture will be recorded
after the measured trials. Strong ordinary-chess and Core claims require separate
playing evidence; vanilla Stockfish does not implement the custom RM objective.

## December 1: first measured iteration

Remote job 1542872 completed the replay audit and five 384-update ablations.
All 160 histories replayed, 149 were actually completed, and all saved terminal
labels had the correct actor perspective. There were 40 full-start games.
Sampled training positions averaged 11.50 pieces; calibration averaged 18.87.
The stopped network's reserved teacher-policy KL rose from 0.44858 to 0.86953.
This supports distribution mismatch and teacher forgetting as concerns; it does
not identify a single causal mechanism. Retrospective subsets of the original
experience are NOT held out for the old stopped checkpoints, which trained on
those games. They are game-disjoint for the newly fitted ablations only.

The first independent mixed evaluator reached 0.23003 MSE on the saved calibration
cohort (heuristic 0.34895, zero 0.25). However, in the fresh 16-game screening cells
at 0.1 seconds/move it scored 43.75% versus the parent and 37.5% versus heuristic
MCTS. The outcome-only independent evaluator scored 40.625% versus parent and
56.25% versus heuristic. The unchanged foundation scored 37.5% versus heuristic.
Intervals are wide; no candidate established a reliable improvement over parent.
The low-MSE candidate is NOT promoted. This is precisely why prediction error
alone cannot establish that a value network helps search.

## Second iteration

Further opt-in ablations separate value-only updates from policy changes,
compare win/draw/loss cross-entropy with scalar outcome MSE, test an independent
heuristic residual, and refine the teacher policy separately. The newer tower
can encode grammar bytes as well as runtime RM progress; the initial ordinary
prototype had only the latter. Existing v1 sidecars remain loadable.

The WDL value is `P(win) - P(loss)`; actual terminal outcomes supply categorical
labels. Teacher scalar expectations supply an explicitly supervised MSE term,
never categorical terminal labels. Teacher policy refinement is supervised;
training the independent value on actual self-play results is RL. These must be
reported separately. Policy-only, value-only, and combined matches are required
to attribute any gain. See [Leela's documented heads](https://github.com/LeelaChessZero/lczero-training/blob/master/docs/heads.md)
for the primary reference motivating the WDL comparison.

New whole-game splits may be stratified by condition, result type and full-start
status. Every trial remains adaptive development research. Further reused
calibration improvements require fresh confirmation before any promotion.

Job 1542889 completed the second offline sweep (2,048 updates each) in 8m47s.
The WDL value-only candidate retained the exact initial policy weights and
reached 0.2361 saved-calibration MSE. Teacher-policy refinement reached reserved
policy KL 0.4366 versus 0.4486 initially; top-move agreement rose from 28.70% to
29.91%. These are modest diagnostic gains, not a strong-chess result.
Job 1542903 screens the unchanged policy with zero, 25%, and 100% WDL value use,
and the teacher-refined candidate, on new development seeds.

The second sweep's source snapshot is commit `785234a`; it records input and
source hashes in `configuration.json`. Its stratified split is different from
the first sweep's hash-modulo split, so their reserved outcome errors cannot be
compared directly. The saved calibration cohort is unchanged and remains an
adaptive diagnostic. In first-sweep sidecar summaries, `teacher_validation`'s
value MSE refers to the legacy policy model's unused value head; use the separate
calibration/outcome metrics for the sidecar. The second sweep reports the actual
independent value in teacher metrics as well.

## Live research dashboard and exports

The read-only dashboard summarizes offline fits, paired match results and the
replay audit. It binds loopback and refreshes every ten seconds:

```bash
python -B -m chess_app.mcts.research_reporting \
  --root /absolute/path/to/mcts-research-20261201-v2 --serve --port 8778
```

On the local machine, tunnel to the exact host running that server:

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 18778:127.0.0.1:8778 jb2154@ilab1.cs.rutgers.edu
```

Open http://localhost:18778. The research dashboard is separate from the old
stopped pipeline dashboard. Static PNG/SVG/PDF figures and CSV comparison tables
can be exported into a new directory after reports exist:

```bash
python -B -m chess_app.mcts.research_reporting \
  --root /absolute/path/to/mcts-research-20261201-v2 \
  --output /absolute/path/to/NEW/figures
```

No password is stored in the repository or experiment configuration. Source
archives can be transferred through authenticated SSH when the compute host
does not have GitHub credentials. Each experiment uses a separate source tree;
running experiments' imported source is not overwritten.

The second MCTS screen finished with 16 games per opponent/candidate cell:

| Candidate | Versus pre-RL parent | Versus heuristic MCTS |
| --- | ---: | ---: |
| Unchanged foundation | 43.75% | 31.25% |
| Same policy + 25% WDL value | 43.75% | 43.75% |
| Same policy + 100% WDL value | 46.875% | 59.375% |
| Refined teacher policy + 25% WDL value | 46.875% | 68.75% |

These results are promising against the heuristic but inconsistent with a
general gain over the parent. They require further paired confirmation and
value/policy ablations, not a declaration of success. The unchanged foundation's
self-match is not exactly 50% because seeds and wall-clock simulation counts
vary; it is a useful indication of measurement noise.

Two additional checks are prepared. Root-only neural policy guidance retains
MCTS and neural policy decisions at each actual turn while using heuristic
priors inside the tree, to measure the inference-cost tradeoff. Parent mode
must be matched when attributing a value gain. This is an opt-in research agent;
production MCTS is unchanged.

Focused teacher generation can add stronger labels on preserved training
trajectories, with four MultiPV lines instead of all legal moves and a larger
node budget. The original teacher's median reported depth was 8–9. Unsearched
moves receive zero target probability but no fabricated centipawn scores.
Calibration/development/final-test games are not ingested. Original teacher
splits are retained, new whole-game assignments match the RL audit split, and
board duplicates never cross splits. Estimates remain supervised labels.

## Third iteration: root cost and hybrid checks

Jobs 1542913/1542914 tested root-only policy guidance for ordinary MCTS/hybrid.
The simple WDL value candidates again failed to beat their matched parent.
For example, the unchanged-policy/full-WDL candidate scored 21.875% versus
parent under MCTS and 37.5% under hybrid. It is rejected despite its lower
outcome MSE. These small screens also show substantial self-match noise under
short wall-clock budgets, motivating fixed-simulation controls and larger
matched confirmation before accepting gains.

Focused-teacher job 1542915 completed in approximately seven minutes and added
2,045 unique labelled positions (the 2,048 request was limited by available
nonduplicate training states). Combined with the original corpus there are
10,442 teacher positions: 8,320 training and 2,122 validation. Original corpus
and experience files remain untouched.

## Fourth iteration: use the recorded action scores

The combined manifest has 235,928 recorded action scores, including 228,068
from the original 8,192 engine roots. The new value-distillation stage derives
the resulting child boards rather than discarding those scores. It reserves
validation roots and all their scored children before admitting training boards,
deduplicates board states and excludes terminal children. Original root/game
split assignments are retained. No calibration or Core final-test games are used.

The larger evaluator uses full king-relative piece features with shared
piece-square factorization during training. Export folds the shared factors into
the king buckets and tests prediction parity, so inference keeps incremental
updates. This is a float, HalfKA-inspired implementation, not Stockfish's exact
network, feature compression, quantization or weights.

Labels are bounded centipawn-score proxies from the CHILD actor's perspective.
There are 15,621 mate-coded candidate scores in the combined source. A plain
tanh would flatten their distances. The proxy therefore reserves an upper band
for forced-mate estimates while keeping their ordering; ordinary scores remain
below that band. This is supervised conversion guidance, not altered terminal
rewards. Outcome RL remains separate, and a pure teacher-only WDL comparator
is available to check which gains actually require RL.

The stage saves numeric sparse-feature data, original manifest hashes,
position/ranking errors, selected checkpoints, source hashes and fit histories.
Passing the supervised fit is not promotion. Fresh MCTS, hybrid, and subsequent
Core experiments are still required before any claim of useful learned search
or strong chess.

The v4 GPU job 1542935 derived 235,255 nonterminal child states (188,424 train,
46,831 reserved). The 6.3M-parameter critic selected update 1,792 and stopped
after 3,328 updates. Reserved proxy MSE was 0.15795 versus heuristic 0.17453,
but best-child agreement was 18.85% versus heuristic 20.38%. This is inadequate
evidence for deploying the student as a stronger playing evaluator.

## Fifth iteration: frozen pretrained NNUE

The user explicitly approved a pretrained frozen Stockfish NNUE backbone.
Our policy, MCTS, optional tactical alpha-beta and RM remain project components.
Stockfish full search remains a teacher/opponent; agent leaf queries request
static NNUE inference only. Pretrained strength must be credited to Stockfish.

The official sf_18 source archive SHA256 is
`22a195567e3493e7c9ca8bf8fa2339f4ffc876384849ac8a417ff4b919607e7b`.
`scripts/prepare_frozen_nnue.py` copies a pristine source tree to a NEW external
directory, adds `frozen_eval`, disables the go/bench command entry points, exports
the pinned networks from the existing official binary, verifies their name/hash
prefixes and records the patch/network hashes. External source retains GPLv3,
Copying.txt and AUTHORS. No upstream source is vendored into this repository.

The adapter uses the big network's static PSQT plus positional output, converted
to UCI centipawns for the side to move. It works in check and performs no engine
tree search. A monotone arctangent maps scores inside (-0.98,0.98), leaving actual
controller terminal wins/losses at +/-1. Its process/cache is local to each worker.
The exact board FEN is sent; RM states and terminal outcomes remain authoritative
in our controller and search. This ordinary NNUE value is not an RM return model.

Before scaling, `endgame_probe.py` measures conversion on reserved teacher-mate
study positions, paired with their color mirrors, reset clocks/history disclosed.
Draws fail conversion; cutoffs remain unresolved. Fixed simulation budgets,
optional ordinary actor-context normalization and symmetric seeds make controls
less dependent on wall-clock speed and irrelevant challenge-owner metadata.

Focused teacher analysis found forced-mate witnesses in sampled positions from
56 of the 80 drawn old training games. This does not make their eventual draw
labels incorrect: it demonstrates that the policy often failed to convert wins.
Preserve the pretrained backbone rather than replacing it with those outcomes.

The v5 helper build (1542939) completed; real protocol checks returned static
start-position and in-check values and `search_disabled` for a go command.
First conversion screens at 128 simulations, PUCT 1.5, root neural policy and
the original stateless MCTS were inadequate: MCTS job 1542940 recorded 3 wins,
8 draws and 5 cutoffs; hybrid job 1542941 recorded 2 wins, 9 draws and 5 cutoffs.
These are 16 games each on eight mirrored reserved cases. No promotion or RL
scale-up is justified by those results. Their point is to expose a conversion
failure before consuming another long training allocation.

Opt-in tree reuse now retains only nodes matching the exact history AND the
complete controller snapshot, including repetition/temporal RM state. Root
priors are refreshed and old root noise removed. Training targets count only
NEW simulation visits, so reused visits cannot produce probabilities summing
above one. The old stateless default is preserved. Further conversion screens
compare lower exploration and reuse before choosing a training configuration.

`frozen_rl.py` supplies a create-only, bounded online experiment once qualified:
new MCTS visit targets, actual completed-game terminal labels for the separate
auxiliary student value head, teacher replay, initial-policy KL anchoring and
teacher-regression stopping. The pretrained NNUE has no optimizer parameters.
Policy snapshots are frozen across each eight-game round. Whole trajectories,
PGNs, selected source/checkpoint hashes, optimizer checkpoints, JSON and CSV
losses remain available. Its final checkpoint still requires a separate frozen
playing comparison with the same pretrained backbone on both sides. It does
not automatically restart or promote the earlier failed learning pipeline.

V6 bounded conversion checks did not repair the issue. On the first four of
the same reserved cases (eight games), reuse alone (1542947) produced two wins
and six draws, lower PUCT 0.2 alone (1542948) zero wins/eight draws, combined
(1542949) one win/seven draws, and hybrid combined (1542950) one win/seven draws.
These parameters are rejected as a sufficient conversion fix.

The next opt-in MCTS changes preserve exact terminal proofs separately from
estimated values (MCTS-Solver) and optionally mix implicit minimax estimates
with Monte Carlo means. Proofs arise only from an actual terminal game or a
complete minimax child proof. A high NNUE score cannot mark a state solved.
Tests recursively verify a complete forced-mate witness against every legal
defence, and ensure solved/reused roots still produce normalized NEW visits.
References: [MCTS-Solver](https://staff.ru.is/yngvi/pdf/WinandsBS08.pdf),
[implicit minimax backups](https://arxiv.org/abs/1406.0486).

Another diagnosed defect is teacher-target dilution: the old CP-temperature
120 softmax gives mate-in-1 and mate-in-5 almost identical probabilities.
`policy_distillation.py` creates a new corpus with independent CP and mate-move
temperatures, preserves the original episode split, and samples both mating
and general positions. Reserved teacher KL plus mate-subset KL selects a policy;
the value head receives no supervised updates in this fit. These revised KL
numbers cannot be compared numerically with the old target-distribution KL.
This is explicitly supervised repair, not RL. Conversion and playing tests
with frozen NNUE follow before any policy improvement claim.

V7 supervised repair job 1542978 selected update 768 and stopped at 1,536
updates. There were 1,402 train/330 reserved mate-labelled roots. Revised
reserved teacher KL changed 0.72441 to 0.72384, mate KL 1.53561 to 1.44145;
mate top-move agreement did not improve (40.0% to 39.39%). The policy-only-change
conversion screen 1542981 at the original 128-simulation settings produced four
wins/four draws on the same first four cases. This small adaptive improvement
is not general playing strength or a confirmed skill gain.

Solver screens 1542979/1542980 failed on a root-proof/reuse bug, not on a
measured playing result. The immediate-terminal scan recreated children and
could discard the cached winning proof, leaving a solved root without its
witness. Queued follow-up 1542982 was cancelled. The fix preserves existing
children, seeds terminal proofs and tests play-through into the shorter reused
mate as well as opponent-turn RM scans. Known proven losing branches are excluded
when an unsolved alternative exists. Failed source/output directories are kept.

V8 source 97310f6 reruns the corrected search. Old-policy conversion 1543301
recorded three wins/four draws/one cutoff. Mate-aware policy 1543302 recorded
six wins/two draws, complete coverage, under the same 256-simulation, reuse,
solver and minimax-0.25 settings. These eight games reuse four adaptive cases;
this supports further work but does not establish general strength. Full-game
playing screen 1543304 and four-round/32-game online RL pilots 1543306 (MCTS)
and 1543307 (hybrid) are submitted. Each RL round has eight frozen-policy games,
then 16 optimizer updates, with teacher replay and parent KL anchoring.

The next opt-in search comparison uses parent-evaluation-based first-play
urgency instead of fixed zero for unvisited actions. This is a measured
parameter hypothesis, not a default change. See [Leela's FPU documentation](https://lczero.org/play/flags/).

Optional `syzygy_support.py` supplies verified frozen 3/4-piece orthodox endgame
advice and a teacher/control resource. Downloads are pinned to a python-chess
source commit, checked against upstream Git blob hashes, and recorded with
SHA256. Ordinary DTZ/WDL advice ranks moves and supplies bounded leaf estimates;
it never supplies a solver proof or overrides an actual controller terminal.
All nonempty challenge grammars skip this orthodox filter. A tablebase-backed
win is credited external knowledge, not neural learning. Matched policy/RL
comparisons must give the same oracle to parent and candidate, and record hits.
See [python-chess Syzygy documentation](https://python-chess.readthedocs.io/en/stable/syzygy.html).

V8 hybrid conversion 1543303 completed with five wins/three draws. The ordinary
screen 1543304 completed all 16 games: both foundation and mate-aware NNUE-backed
policies won 4/4 versus heuristic MCTS. The mate-aware policy split 2 wins/2 losses
against the NNUE-backed frozen parent; the parent self-control scored 50%.
This supports the frozen evaluator/search route but not a confirmed ordinary
policy gain. Sample sizes remain small and adaptive.

The first online launches 1543306/1543307 failed before collecting games because
the request builder used nonexistent `ChallengeSpec.grammar` rather than `.text`.
The corrected builder reuses the established color-paired weighted scheduler,
with one-third ordinary games and even cycling through every eligible Core
training condition. Complete local run checks now exercise actual mate completion
and a cutoff: only the completed game supplies its actual +1 terminal target and
sets computational `rl_verified` after an optimizer update. Strength stays false.

Hybrid budget audit also exposed an important limit: the old 64-node iterative
budget cannot complete opening depth two even with constant-cost value queries.
The value-only callback now lets native NNUE leaves skip policy/features, and
experimental tactical limits are explicit shared CLI/config parameters across
training and evaluation (new research defaults 256 nodes / 0.05 seconds). Search
logs count completed depth-one and depth-two-plus calls; a partial iteration
still never replaces the last completed depth. Legacy production defaults are
unchanged. Read-only screens can stream completed indexed pairs while RL replay
retains deterministic request order. Conversion exports save PNG/SVG/PDF and CSV
with case/budget/source hashes, external-tablebase hits and unresolved counts.

The corrected v9 source is 76cdd73. Ordinary MCTS RL 1543339 and hybrid RL
1543341 each collect four rounds of eight games and perform 16 updates per
round. Frozen follow-up screens 1543359/1543367 compare each final policy with
its own saved initial policy and heuristic MCTS, four color pairs per opponent,
128 simulations, no move-time cap, 300 seconds per game. Both parent and
candidate have the same frozen NNUE and search options. The first MCTS round
completed eight games: six checkmates and two actual rule draws, then 16 updates
with 1,024 resampled terminal-outcome optimizer observations. That count includes
replay, not 1,024 distinct games. Initial fit diagnostics are not a skill claim.

V10 source 14fc5be resolves the upstream default branch before pinning downloads.
The verified 70-file, 4,346,656-byte Syzygy inventory comes from python-chess
commit b8c8ea2312666e20eb66d55d47b3316491e2e5fc. Real probes returned mate-in-one
and rook-conversion advice; castling positions were skipped. Separate jobs
1543391 (tablebase advice) and 1543421 (parent FPU only) use the same four mirrored
conversion cases and 256-simulation settings as the v8 MCTS control. Their
future results must retain their external-knowledge versus search attribution.

`research_reporting --online --root RESEARCH_ROOT --output NEW_DIRECTORY`
exports online histories and frozen playing comparisons as PNG/SVG/PDF plus
CSV and provenance JSON. Auxiliary outcome MSE is explicitly labelled as a
head not used in search. New online summaries distinguish collected policy/
terminal-label positions from resampled optimizer outcome observations.

The v9 ordinary MCTS pilot completed all 32 full games in 627 seconds, with
64 optimizer updates and 4,096 resampled terminal-outcome observations. Its
reserved teacher KL ended at 0.72807 (initial approximately 0.72384), below the
configured regression stop. Hybrid and frozen playing checks are separate;
those training counts do not demonstrate an RL playing gain.

`research_matches` also accepts a separate `--opponents stockfish` executable
for ordinary chess only. Each worker uses Stockfish Skill Level 20, strength
limiting disabled, one thread, 16 MB hash and an explicit fixed node budget.
The actual engine ID/settings and executable hash are recorded. This opponent
is distinct from the search-disabled NNUE leaf helper. A fixed-node Stockfish
result is neither a human Elo estimate nor a claim about unrestricted Stockfish.

Full-Core opening audit on the current registry retained all 50 training
conditions, nine validation conditions and ten untouched test conditions. Only
validation CH000189 was quarantined for a proved opening loss. This is a
bounded opening check, not a proof that every remaining condition is winnable.
`research_matches --scope core` evaluates that full eligible validation scope.
Core entries are constraint definitions driving new episodes, not a collection
of expert chess moves. Stockfish teacher positions are a separate corpus.

The value-only control 1544344 fixes policy weights, MCTS settings, openings and
color-pair seeds, then compares frozen NNUE leaves with heuristic leaves over
eight pairs. This separates the pretrained evaluator's effect from a neural
policy or search-code change. Stockfish screens 1544338/1544339 compare initial
and post-RL policies at 256 MCTS simulations against 1,000-node Stockfish 18,
two pairs per policy and variant. These are explicit limited-budget checks.

Syzygy advice conservatively skips a position when its current reversible-move
clock plus rounded DTZ approaches the 50-move boundary. Placement-only WDL
assumes a fresh zeroing clock. Actual controller history/terminals still govern;
tablebase estimates never become MCTS proofs.

The first ordinary MCTS RL parent comparison returned two wins, three losses
and three draws (43.75% points, eight games); no RL gain is established. Keep
the initial policy as the baseline. A narrower replay experiment uses
`research_cycle --variants anchored_heads --selection policy
--ordinary-actor-context`: shared encoders stay frozen, actual MCTS visits and
terminal outcomes train their separate heads, and teacher replay/parent KL
anchor the policy. Selection uses reserved visit KL plus reserved teacher KL,
not auxiliary value error. Checkpoints exceeding the configured teacher-KL
regression limit are ineligible. This is offline fitting of saved real RL
experience, not new self-play or a strength claim. Frozen playing checks follow.

V9 ordinary MCTS finished its frozen screen with seven wins/one draw against
heuristic MCTS, and two wins/three losses/three draws against its own initial
policy. Hybrid finished with six wins/one draw/one cutoff against heuristic,
and four wins/one loss/two draws/one cutoff against its own initial policy.
The hybrid parent result has 62.5%-75% points per planned attempt, allowing the
cutoff to be a loss or win. These are unresolved-outcome bounds, not confidence
intervals. Its three completed pairs alone average 83.33%, which omits the
known loss paired with the cutoff and must not be presented as the full score.

The read-only dashboard and exports distinguish complete-pair diagnostics from
whole-attempt bounds. Inadequate cells remain in the outcome plot and CSV; they
are excluded from the complete-coverage confidence-interval plot. Pure playing
screens can also use `research_reporting --online` without training histories.
Exports retain initial/final candidate labels, configuration hashes and all
unresolved outcomes. Historical reports are augmented only in memory.

V10 parent-FPU conversion 1543421 recorded two wins/six draws, versus six
wins/two draws without that change. Parent FPU is rejected for the current
candidate. Frozen Syzygy advice 1543391 converted all eight mirrored cases,
with 4,234 recorded tablebase hits, credited external finishing knowledge.
Fresh hybrid confirmation 1544352 gives both parent and candidate identical
NNUE/Syzygy access, new search seeds, eight color pairs and 600 seconds/game.

Both initial and post-RL policies lost 4/4 ordinary games against the explicit
1,000-node Stockfish opponent, for both MCTS (1544338) and hybrid (1544339),
at 256 MCTS simulations. This is a clear gap from the desired strength target.
Full-Core jobs 1544359/1544360 are held while stronger move guidance is tested;
their immutable scripts/plans remain available. The broad 152-attempt plan is
a bounded coverage experiment, not an accepted extensive-training recipe.

The next controlled search experiment mixes the neural root prior with static
NNUE evaluations of the actual compliant child positions. RM terminal outcomes
are used directly for terminal children. The model still uses its own MCTS and
project alpha-beta search; no Stockfish move/PV/search query is introduced.
The blend defaults to zero. A matched root-weight grid and larger fixed
simulation budget distinguish guidance from simply spending more search.

The matched-value control 1544344 completed 16 games: frozen NNUE leaves beat
heuristic leaves with the identical policy and MCTS settings by 11 wins, one
loss and four draws (81.25% points). This supports the backbone route; its
eight-pair exploratory interval remains wide. Anchored-head replay 1544348
scored eight wins against heuristic and two wins/one loss/five draws against
its initial policy. Neither small result establishes general strength.

Fresh hybrid policy confirmation 1544352 returned seven wins/eight losses/one
draw, complete coverage, so the earlier positive RL screen did not replicate.
The initial supervised policy remains the baseline. Root-guidance MCTS grid
1544364 at 1,024 simulations lost 8/8 with static prior weight 0.5; the weight-0
control won one/lost seven against 1,000-node Stockfish. Keep the optional prior
disabled. Hybrid grid 1544365 and all-node neural-policy test 1544371 follow.

The next tactical option is the project's bounded capture/promotion quiescence
search, including all compliant check evasions. It uses value-only callbacks,
actual controller terminal returns, and a shared node/time budget across
iterative depths. Checked frontier leaves request a deeper iteration; resource
cutoffs retain the last completed estimate. Stand-pat is an estimate, never an
actual controller action or solver proof. Quiescence counters are separate
from full-width depth counters. This follows the horizon-effect motivation in
[Stockfish's search source](https://raw.githubusercontent.com/official-stockfish/Stockfish/sf_18/src/search.cpp),
with a separate project implementation retaining the complete RM history.

`quiescence_audit` compares raw and extended board values with fixed-node
Stockfish teacher scores on preserved ordinary match positions. It samples
played histories after the opening, deduplicates exact shared histories,
excludes claimable draws to avoid draw-protocol mismatch, and averages positions
within each game before averaging games. It performs no optimization and makes
no RM-outcome or playing-strength claim. JSONL/CSV retain positions, histories,
actual teacher nodes/depths, per-band errors and quiescence completion coverage.

`policy_mechanics` checks another possible explanation without fitting weights:
whether bounded residual logits saturate into a shared offset that leaves the
heuristic ranking unchanged. It reports raw-score spread, tanh slopes, relative
correction range, heuristic agreement, teacher support and tie-aware agreement.
Teacher best-move ties are not treated as unique labels. This is a diagnostic
hypothesis; the saturation test fixture does not imply real checkpoints saturate.

Real policy diagnostics 1544460 found negligible saturation. The mate-aware
policy changed the heuristic's top choice in about 58% of 512 sampled reserved
positions. Tie-aware best-teacher agreement was 31.84%, versus 29.30% for the
heuristic; teacher top-four support was 90.43%. These are modest ranking gains,
not proof of strong chess. The corpus contains 8,320 train/2,122 validation
positions, averaging 19.61/18.94 pieces and 26.41/25.52 legal actions.

The same diagnostic job measured 120 played ordinary positions from 16 games
against 20,000-node Stockfish teacher scores. Equal-game proxy MSE changed from
0.04418 raw to 0.03391 with 128-node/0.02-second quiescence and 0.02377 with
512-node/0.1-second quiescence. Checked-position error changed from 0.08265 to
approximately 0.0167/0.01635. Completed iterations covered 99/120 and 119/120
positions respectively. This supports stabilizing tactical leaf values; frozen
playing grid 1544506 tests whether that improves actual games.

Pure MCTS also has an opt-in check extension. It continues the same simulation
past a newly expanded checked node, with a neutral initial estimate instead of
trusting an unstable static checked-position value. A three-simulation poisoned
capture fixture verifies that the extension changes the choice without invoking
alpha-beta, and a checked-root test retains actual RM history and proof status.
Root simulation counts remain fixed; extra expansions are logged separately.

Completed tactical screens did not translate proxy improvements into a clear
Stockfish gain. Job 1544506 lost all eight games in both the 128-node/0.02-second
full-width and quiescence profiles. Hybrid root-guidance job 1544365 scored one
win/one draw/six losses with weight zero; weight 0.5 produced six losses/one
draw/one cutoff. Job 1544651 returned, at 1,024 MCTS simulations, seven losses/
one draw for check extension with NNUE scale 400; one win/seven losses for check
extension with scale 100; and one win/one draw/six losses without extension at
scale 100. All used the same 1,000-node Stockfish opponent. These small adaptive
results justify neither promoting check extension nor claiming Stockfish-level
play. The legacy full-Core jobs remain held pending a better policy recipe.

The next policy experiment expands stronger teacher rollouts rather than
changing a decoder that the diagnostics found unsaturated. It excludes all
previous teacher boards and mirrors from a fresh episode holdout, freezes the
unused value head during policy-only distillation, and monitors retention on
the older reserved teacher set. Online follow-up can restrict updates to heads
or rule-context encoders and isolate auxiliary outcome gradients. Actual
terminal outcomes remain the only RL value labels; the frozen pretrained NNUE
continues to supply deployed board values. No strength claim follows from a
lower supervised loss.

Stronger teacher rollout job 1544660 collected 32,925 positions from 926 retained
episodes: 26,539 training and 6,386 validation positions. The whole-episode split
also passed a stricter read-only audit using legal en-passant state and mirrored
boards: zero train/validation overlap, zero earlier-corpus overlap, zero episode
overlap. Four duplicate legal states remain within training only. Selected
epoch 13 reduced new reserved policy KL from 1.55529 to 1.43854 and increased
top-move agreement from 24.07% to 26.35%. Earlier-teacher KL changed from 0.72384
to 0.77112, within the configured retention bound. The auxiliary value head was
not optimized; changing shared policy features can still change its unused
predictions. Frozen comparison job 1544672 measures actual playing effects.

The 1544668 full-width/quiescence comparison returned seven losses/one draw for
full-width alpha-beta and eight losses for full-width plus quiescence, each
over eight games against 1,000-node Stockfish. Do not promote this extension.

The next optional RL term uses actual terminal outcomes in the policy loss,
instead of relying solely on search-target distillation and an auxiliary
outcome head. Its conditional frozen-search/neural mixture records exact
behavior probabilities. A clipped fresh-state actor surrogate differentiates
that mixture; it does not differentiate MCTS. Fresh completed trajectories
alone supply actor returns. Tests verify opposite policy gradients for wins
and losses, clipping, exact initial probability ratios and cutoff exclusion.
The feature remains experimental until measured in frozen games.

Frozen teacher-policy comparison 1544672 completed with 256 MCTS simulations
and eight color pairs per cell. Against the same starting policy, the new MCTS
policy scored two wins/nine losses/five draws (28.125% points). Against
1,000-node Stockfish, the starting policy scored one win/fifteen losses and the
new policy lost all sixteen. Both hybrid policies scored fifteen losses/one
draw against Stockfish. Hybrid head-to-head returned seven wins/five losses/
two draws/two cutoffs, with whole-attempt points in [50%, 62.5%]. This is
inadequate coverage and does not establish improvement. The lower supervised
KL did not translate into a usable policy promotion; retain the v7 policy.
Saved figures and provenance are in `v21/figures-teacher` and
`v21/figures-policy-screens`.
The completed reports, configurations and outcome figure are also preserved
in the repository's [evidence directory](../../mcts_training/evidence/README.md).

Job 1544767 runs the next bounded Core diagnostic from immutable source
`8724b81` in v22. Both variants start from v7, with four workers each, 128 MCTS
simulations, 19 rounds of eight attempts and a 5,400-second training cap per
variant. It uses context/head-only optimization, isolated auxiliary critic
gradients, teacher/initial-policy retention, 256-game replay, 10% neural
behavior exploration and terminal actor loss weight 0.5. Both variants recorded
active terminal actor optimizer samples in their first round. This proves the
direct policy objective executes on real completed outcomes; it is not yet
evidence of improved play. Actual rule/color coverage and frozen comparisons
against the matched starting policy remain required before recommending the
recipe. Superseded v15 and v21 jobs were cancelled, with their artifacts kept.

Both v22 fits completed their requested 19 rounds with `round_budget`, rather
than the time or teacher-regression stop. Their measured coverage is:

| Variant | Attempts / completed games | Optimizer updates | Collected actor positions | Active actor optimizer samples | Rule/color cells with terminal outcomes |
| --- | ---: | ---: | ---: | ---: | ---: |
| MCTS | 152 / 102 | 152 | 5,924 | 9,725 | 70 / 100 |
| Hybrid | 152 / 91 | 152 | 4,562 | 9,721 | 63 / 100 |

Both supplied search-policy targets for all 50 training rules in both colors.
Terminal outcome coverage is incomplete, as the last column shows. Optimizer
sample counts include resampling and are not independent games or positions.
Actual checkpoint audits found zero change in every intended frozen parameter
and nonzero policy changes (L2 0.37297 / 0.37737). Reserved teacher-policy KL
finished at 0.723126 / 0.723419. These checks verify the configured learning
mechanism and retention; they do not establish playing improvement. Complete
summaries, histories, coverage and checkpoint hashes are preserved in
[Core training evidence](../../mcts_training/evidence/20261201-core-training-evidence.json).

The MCTS frozen ordinary screen returned one win/one draw against its initial
policy and two wins against heuristic MCTS, at 128 simulations. This one-pair
lead warrants fresh confirmation, not promotion. Job 1544944 requests eight
fresh ordinary color pairs without changing the trained weights or search
recipe. No further training is scheduled.

A protocol audit identified a necessary Core control: only the candidate is
challenged, so its raw score against an unconstrained parent is not an equal-role
head-to-head learning measurement. Job 1544810 repeats both variants' screens
with their initial policies in exactly the same challenged role. Source,
resource, condition, seed and budget checks protect the comparison. The
`policy_comparison` report keeps ordinary results separate, retains all planned
games and bounds unresolved outcomes. These bounds are not confidence intervals.

Both same-role control screens completed all forty planned games. Their Core
change bounds include both improvement and regression, so neither arm
established an overall learning gain. MCTS's one-win/one-draw ordinary lead
failed fresh confirmation: job 1545001 returned **four wins, ten losses and two
draws**, all sixteen games completed, 31.25% points against its starting policy.
The earlier supervised policy remains the reference. The first confirmation
launcher, job 1544944, failed in nine seconds with zero games because spawned
workers re-entered an unguarded wrapper; the new run used the existing module
entry point and preserved the failed output separately. No additional training
or policy promotion follows from this pass. See the
[verdict and artifact index](MCTS_RESEARCH_VERDICT_20261201.md).
