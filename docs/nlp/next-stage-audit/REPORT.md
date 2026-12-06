# NLP error analysis and next-stage audit

[Prediction errors, complexity tables, and detailed planning notes](../../../artifacts/nlp/review-evidence/next-stage-audit/)

## Executive finding

The selected FLAN-T5 Base/native checkpoint is syntactically reliable but not semantically reliable. Epoch 15 reproduces **27/67 (40.30%)** exact matches on Generic Core validation and **9/60 (15.00%)** on Core NLP validation; 125/127 outputs are executable. The dominant issue is not grammar production. It is binding familiar concepts to the correct actor, piece role, operator, constant, and clause structure.

This is an investigative report only. It used stored epoch-15 validation generations and did not run inference, inspect Core test, train a model, or alter data, releases, splits, annotations, production code, or ignored artifacts.

## Evidence and method

`prediction-errors.csv` contains all 127 examples and permits multiple labels per miss. Labels are deterministic AST/token-difference heuristics followed by spot checks; they are useful audit labels, not semantic proofs. `complexity-analysis.csv` contains all 599 train, 67 Generic Core validation, and 60 Core validation rows. Native target counts use the selected checkpoint tokenizer. AST measures use the repository parser. Lexical neighbors use word-set Jaccard; structural neighbors use grammar-token Jaccard.

The complexity class is a precedence label: temporal, quantified, compound, fundamental, then compositional. It is interpretable but lossy: a short quantified rule can be harder than a longer templated temporal rule, and grammar length does not encode linguistic ambiguity.

## Error findings

There are 91 misses. Multi-label occurrences are led by incorrect composition (78), logical operator/negation (48), actor/bilateral scope (45), constants/squares (33), extraneous requirements (29), moving-versus-captured piece type (28), geometry (28), and missing requirements (27). Quantifier/binding (17), temporal/deadline (15), and history (9) are smaller but concentrated in Core. Only two outputs are invalid.

Representative failures:

- EX000097 drops the capture half of “cannot check or capture.”
- EX000154 maps “capture with pawns” to captured pawn, confusing mover and captured piece roles.
- EX000351 drops SELF and invents captured-pawn scope for “a capture on your turn.”
- EX000371 changes `OR(CHECK,CAPTURE)` to a conjunction with `NOT(CAPTURE)`.
- EX000517 repeats the parity test and loses the previous-piece identity comparison.
- EX000602 is incomplete on nested pawn-distance quantification.
- EX000661 translates “checkmate with a knight move” as a prohibition rather than `AT_END`.

EX000312 is structurally reordered `AND` and is semantically equivalent under conjunction commutativity. Together with one other candidate, normalization can explain at most two of 91 misses before manual proof, so it cannot change the development conclusion.

The errors recur across configurations: at their selected epochs, 86–91 examples fail both the selected run and each small/native, small/grammar, and base/grammar comparison. This is strong evidence of shared coverage/composition weaknesses.

## Complexity and generalization

Generic Core training is not uniformly harder than Core. It is longer on average (19.66 versus 12.03 words) and slightly larger (21.49 versus 19.60 AST nodes), but Core has 60 unique grammars in 60 rows, while Generic Core validation has only 19 unique grammars across 67 paraphrases. Core is much denser in quantified and temporal structures and has no within-validation paraphrase repetition. Generic Core validation is simpler and narrower than its own training population by target tokens (48.75 versus 68.26) and AST nodes (15.09 versus 21.49).

Accuracy confirms that surface length is not the main driver. Generic Core fundamentals reach 15/28 and compositional cases 7/29. Core reaches only 2/9 on fundamentals, 1/9 compositional, 0/14 quantified, 0/4 compound, and 6/24 temporal. Core therefore contains shorter language but more novel targets and harder compositional/linguistic transfer.

Nearest-neighbor columns show that failures often have high function-token overlap with training while differing in binding or arrangement. Combined with broad individual-function coverage and repeated cross-run misses, this supports “unfamiliar combinations and wording-to-role mapping” more than wholesale absence of concepts. Exact neighbor scores are diagnostic only: token Jaccard ignores tree position and lexical Jaccard ignores syntax.

## Conclusions

Confirmed: syntax constraints work; semantic composition is the bottleneck; Core is not simply an easier distribution; current canonicalization misses a very small number of safe commutative equivalences; current training is single-stage and does not resume optimizer state; greedy constraint state is not beam-safe as implemented.

Hypotheses to test: balanced contrastive families will reduce actor/piece-role errors; cumulative curriculum will help only if earlier tiers remain sampled; beam oracle accuracy will reveal whether ranking rather than candidate generation is limiting.

## Recommended implementation order and acceptance criteria

1. Add **350–500 fundamental semantic targets** with about **700–1,100 total wordings**, prioritizing actor, mover/captured role, polarity, origin/destination, constants, and basic geometry. Accept only parsed, statically valid, reward-machine-compatible, non-holdout identities with lineage and tokenizer checks.
2. Add **120–180 contrastive families** (2–4 targets and 1–2 paraphrases per target; roughly **400–700 examples**) with family-grouped provenance and family-disjoint validation. Require automated single-factor checks and no normalized wording/grammar leakage.
3. Run shuffled and cumulative curricula on exactly the same expanded examples and comparable optimizer-update budgets. Accept curriculum only if it improves both validation populations without a material regression on fundamental-tier validation.
4. Add beam widths 1/3/5 as an isolated decoding experiment. Proceed to reranking only if top-3 oracle gains at least 5 percentage points with executable diversity and acceptable latency.
5. Add only conservative normalization (commutative `AND`/`OR`, independent rule order, alpha-renaming) behind a second reported metric. Preserve historical canonical exact match. Deprioritize broader symbolic equivalence.

Success for the next pass means: ≥99% executability; ≥55% Generic Core validation exact match; ≥30% Core NLP validation exact match; at least a 30% relative reduction in actor/piece-role misses; no Core leakage; and full reproducibility from immutable dataset IDs, seeds, stage manifests, and checkpoint lineage.

