# Plan for 125 new semantic targets

Use the conservative deterministic path for quota control and provenance. The authored batch increased SEQUENCE to six unique grammars, EACH_BLOCK to seven, FORALL to three, COUNT_EVENTS to 13, DEFENDED to eight, ATTACKED to ten, PREVIOUS_TURN to 19, and PLAYER_TURN_NUMBER to 15. This makes it worth reallocating several slots from straightforward milestones and block objectives to temporal responses and explicit history. The 125 targets below include 30 compounds. The compound column is a subset of the family budget.

| Family | Targets | Compound | Implementation direction |
|---|---:|---:|---|
| Quantified board states | 18 | 4 | Extend `quantified_board` to board tests at exact personal-turn checkpoints, terminal quantifiers, and history-conditioned states. Cover empty collections, attack/defense distinction, and grouped units. |
| Triggered deadlines | 15 | 4 | Generalize `within_after_event` by independent trigger and response scope. Add typed events, board-state responses and explicit ply units. Include repeated triggers and the inclusive deadline. |
| Recurring block objectives | 13 | 3 | Extend `each_block_event` with typed and disjunctive special events and post-state conditions. Use complete blocks and contrast with rolling windows. |
| Ordered milestones | 12 | 3 | Extend `sequence_events` to three and four heterogeneous milestones. Include special moves and spatial conditions with observable, feasible orderings. |
| Cumulative event counts | 15 | 4 | Parameterize typed capture/check counts and historical board predicates. Contrast exact versus minimum counts, and use independent completion alongside ordering where feasible. |
| Prerequisite relationships | 10 | 3 | Generalize `before_events` to mixed actor scopes and board predicates. Explicitly pair optional guarded events with mandatory prerequisite completion where intended. |
| Conditional responses | 12 | 3 | Generalize `when_event` to typed response, movement geometry and safe destinations. Add a nonmating trigger profile and distinguish same-turn satisfaction from later response. |
| Opening objectives | 10 | 2 | Extend `within_event` with color-aware destinations and exact personal-turn event goals. Keep actor counts separate from global plies. |
| Terminal comparisons | 10 | 2 | Extend `end_piece_count` and board-state terminal profiles to side comparisons, differences and counts that fit the token budget. Weighted material expansions are deferred. |
| History and periodic restrictions | 10 | 2 | Add prior-origin/category and rolling-window builders. Extend `periodic_move` with required polarity and global-versus-personal counters. |

## Implementation order and acceptance gates

1. In `chess_app/nlp/deterministic.py`, introduce typed parameter builders for actor-scoped events, captured type, special moves, geometry, board queries, and turn counters. Reuse `render` and `parameters` for existing CLI compatibility. Add named profiles instead of using a full cross product. Give each target a primary family and each profile a structural quota so changing only a threshold, square or piece does not fill a family.
2. Add profile-specific positive and negative fixtures. For temporal variants test exact deadline, early termination, same-ply prerequisites, repeated triggers and incomplete blocks. For compound proposals use explicit compatible pairs with fixture evidence. Avoid the current unfiltered shuffle-and-concatenate mode. Preserve profile ID, parameters, component IDs, scope, generator version and seed in the proposal.
3. Exclude an existing grammar even when wording is new. Compare canonical rule sets and equivalent commutative and alpha-normalized forms against the prospective inventory, Core, and the registry. Use normalized wording and lineage checks against active evaluation collections. Treat retired splits as historical membership. Apply both tokenizer budgets to the serialized target and report the agent byte count independently. Route over-512-byte candidates through the NLP-only compatibility queue until the shared target contract supports it.
4. Generate proposals with stable sort order before seed-based sampling, then validate, compile and evaluate fixtures. Count unique targets and compounds after filtering. Report deficits by profile and vary structure before relaxing a quota. A 100-target fallback should keep about 25 compounds and reduce simple event and terminal thresholds before dropping quantification or history coverage.
5. After acceptance, use the existing proposal ingestion adapter with a stable run ID. Keep examples machine-checked and preserve source annotations and release ledgers.

## Separate wording expansion

Budget 50 additional paraphrases for existing targets that have few or zero wordings. Allocate 10 to temporal prerequisites and sequences, eight to triggered deadlines and next-turn responses, six to recurring blocks, six to quantified attack and defense, six to historical and cumulative counts, six to previous-turn and exact personal-turn patterns, and eight to compound rules. Each wording has one primary allocation. For a target with no paraphrases, start with one materially different sentence structure. Use a second only where it can cover a different phrasing convention without altering the trigger, actor, polarity, unit, boundary or completion requirement. Carry canonical anchors and grammar hashes through export and import. These 50 wordings are separate from the 125 new grammar targets.
