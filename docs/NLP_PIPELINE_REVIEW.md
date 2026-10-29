# Natural language pipeline review — October 24, 2026

The pipeline is a sound foundation for supervised translation experiments and
reviewed chess integration. It is ready for a larger annotation and training
iteration. It does **not** yet establish a reliable natural language translator,
and additional data is not the only remaining work. Two implementation issues
also deserve correction before relying on automated model selection or claiming
that every accepted translation is executable.

This review inspected the implementation, reran software tests, checked the
frozen pilot dataset, and loaded the saved pretrained-model learning-check
checkpoint for actual inference. No new pretrained training run was performed.
Implementation code, canonical data, existing checkpoints, environments, and
earlier experiment reports were left unchanged. New review artifacts preserve
the findings below.

**What was verified**

| Check | Result |
| --- | --- |
| Project and data-collection Python tests | 145 passed; optional NLP training module skipped in the base environment |
| Optional real tiny-T5 training tests with existing isolated dependencies | 2 passed, including optimization and checkpoint save/load |
| Template baseline against starter references | 49/49 status and canonical matches; 256/256 explicit fixture checks |
| Frozen pilot dataset load and integrity checks | Passed; 30 train / 9 validation / 10 test examples |
| Saved learning-check checkpoint, training inputs | 3/3 exact translations; 26/26 fixture checks |
| Same checkpoint, existing paraphrase diagnostic | 1/3 exact; one valid but wrong rule and one malformed rule |
| Same checkpoint, eight additional review probes | 0/8 exact; six accepted wrong results and two syntax failures |
| Current collected source audit | 971 records; 134 eligible reviewed texts; no source grammar annotation fields |

The additional probes use existing starter meanings and mostly existing starter
wording. They illustrate concrete failures; they are not an independently
authored frozen benchmark or an estimate of general accuracy. Full generations,
expected results, fixture results, and errors are in
the local historical artifact `artifacts/nlp/pipeline-review-2026-10-24.json`
(excluded from Git; see [artifact scope](../artifacts/nlp/README.md)).

The source file SHA-256 remains
`34fddc0cca7bdc0c8f42acf95d744c3a6919342a9f2b595e2cd91c9088892dcc`, matching
the preserved pilot audit. Base tests used `-B`, disabled pytest's shared cache,
and created fresh temporary test directories. Optional tests and inference used
the existing isolated libraries in offline mode, without installing packages.

**Findings, in priority order**

1. **The learned translator is still a training-fit demonstration.** Repeated
   inference confirms that `Chess, but you can only capture with pawns.` becomes
   a prohibition on pawn captures, reversing its intended meaning. An opponent
   restriction becomes a SELF restriction. A history request and an ambiguous
   request both receive executable pawn-capture rules. Parser/type validation
   correctly rejects malformed syntax, but cannot catch these valid wrong
   meanings. The updated trainer has passed integration and three-example fit
   checks; a successful broader run with independent validation and final-test
   evidence is still missing. The old broader pilot failed, and does not measure
   the updated trainer's eventual quality.

2. **Checkpoint selection can reward a meaningless permissive rule.**
   [`checkpoint_score`](../chess_app/nlp/training.py) ranks unbalanced legal-move
   agreement before status or canonical correctness. On all 49 starter
   examples, a constructed translator that always emits
   `CHALLENGE(FORBID(NEQ(ACTOR(T),ACTOR(T))))` allows every legal move and receives **83.55%**
   macro behavior agreement, despite **0%** canonical matches, **0%**
   forbidden-move recall, and **100%** false acceptance of rejected requests.
   The current ordering prefers it to a constructed translator that is exact
   on 41/49 examples and abstains on the other eight, with no false acceptance
   and 78.38% behavior agreement. This demonstrates an objective weakness, not
   that an existing trained checkpoint was selected for this reason. Before
   broader experiments, make selection sensitive to both allowed and forbidden
   moves and to false acceptance; retain the separate metrics and raw outputs.

3. **Numeric canonicalization breaks an execution guarantee at an edge case.**
   In [`expression_text`](../chess_app/nlp/contracts.py), `str(float)` can emit
   scientific notation that the grammar parser does not accept. For example,
   constructing a translated result with
   `CHALLENGE(FORBID(GT(DISTANCE(FROM(T),TO(T)),0.0000001)))` succeeds and stores `1e-07`,
   but calling `compile()` on that result fails. Large decimal floats have the
   same problem. Existing integer-based starter examples are unaffected.
   Reject unsupported numeric representations or serialize them losslessly in
   accepted grammar syntax, then test that accepted results survive
   serialization, compilation, and the chess observation boundary. Reproductions
   for this issue and checkpoint selection are in
   the local historical artifact
   `artifacts/nlp/pipeline-review-diagnostics-2026-10-24.json` (excluded from Git).

**Why the overall design makes sense**

The learned model proposes a restriction once per challenge. The deterministic
parser, type checker, and evaluator execute it; human review establishes whether
its meaning matches the source. That separation fits this problem. Training a
translator and training a chess policy are different tasks, and the code keeps
their interfaces separate.

The annotation path checks source eligibility and exact text freshness, demands
a named reviewer, and requires both allowed and forbidden fixtures for translated
labels. Grouped splits connect shared families, text, canonical targets, and
source videos. Training masks padding, refuses silent truncation, checks target
tokenization, performs generated validation, and saves best/final checkpoints.
Evaluation penalizes invalid or missing predictions and measures actor-sensitive
move behavior. Export requires semantic review, while PPO enforces the supplied
grammar. These are appropriate controls. Review attestations and fixture quality
still depend on the annotator.

**What to do before scaling or making a quality claim**

- Correct the checkpoint objective and numeric round-trip issue above.
- Collect **reviewed sentence-to-grammar pairs**, plus explicit ambiguous and
  unsupported labels. Additional unlabeled challenge text cannot directly train
  the current supervised objective. The existing 49 starter examples are
  developer references, and the collected draft is still unapproved.
- Add varied actor, negation, exception, conjunction, numeric, and file/rank
  examples with distinguishing legal-move fixtures, including both colors,
  captures, quiet moves, en passant, promotion, and castling where relevant.
- Keep family-held-out evaluation for new-rule generalization, and separately
  evaluate new wording of familiar rules. The primary split deliberately keeps
  identical canonical targets together, so it does not directly measure the
  second task. The collected-label CLI currently requires exact source text;
  independently written reviewed paraphrases need an explicit ingestion path
  with parent provenance and shared family grouping.
- Freeze a new final benchmark before tuning; the original pilot test results
  have already been inspected. Train a broader updated-native-tokenizer run,
  inspect failures, and compare multiple seeds before claiming improvement.
- Assess grammar coverage during annotation. History, engine judgments,
  persistent piece identities, and temporal objectives need language/evaluator
  work. More translation data cannot add those capabilities. The baseline's
  current 6 translated / 23 unsupported / 105 ambiguous decisions are review
  suggestions, not established capability labels for all 134 texts.

The practical next step is a reviewed data pilot with these implementation and
evaluation corrections. The evidence supports proceeding with that work; it
does not support unattended use of new model-generated restrictions.

**Follow-up on October 24**

The two implementation findings above have now been patched. Checkpoint selection
uses per-sentence balanced allowed/forbidden accuracy with an explicit
false-acceptance penalty. NLP results reject numeric values whose canonical
form would use unsupported exponent notation. The 36 dependency-light NLP tests
pass, including new reproductions of both issues. Historical inference results,
diagnostic artifacts, checkpoints, and the original experiment records remain
unchanged; these code fixes do not improve the existing model's learned meaning.

An optional pretrained OpenAI API backend and a hidden-key PowerShell launcher
were subsequently added for same-day use without local training. Final checks:
169 project/data-collection tests passed, with one optional module skipped in
the base environment; both optional real training tests passed separately. API
transport tests use simulated responses. No live API call or API translation
quality measurement was possible without credentials. See the updated operating
guide for the runnable command and its limits.

The user subsequently selected the local fine-tuning route. Two local training
experiments and explicit known-rule scoring are now recorded in
[LOCAL_TRANSLATOR.md](LOCAL_TRANSLATOR.md). The latter matched 20/24 developer
wording probes, including four remaining meaning errors; these results do not
remove this review's requirement for semantic approval and fresh evaluation.
