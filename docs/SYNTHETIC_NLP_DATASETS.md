# Synthetic Grammar v1.1.0 datasets

`chess_app.nlp.synthetic` is a deterministic, offline grammar-first pipeline
for the existing FLAN-T5 contract. It constructs typed ASTs, validates them
with the production validator, serializes canonical `CHALLENGE(...)` targets,
and renders rule-aware English. It neither trains a model nor calls an API.

## Schema and provenance

Records retain the existing `text`, `target`, `group_id`, fixture, and status
fields consumed by training. They add:

- `meaning_id`: stable canonical-target hash.
- `provenance: deterministic_synthetic` and `human_reviewed: false`.
- `generation`: recipe, seed, template variant, tier, features, parameters,
  depth, and split signatures.
- `validation`: structural round trip, semantic sanity, optional evaluator
  fixture, and human-review status.

Externally supplied paraphrases can pass through
`import_external_paraphrases`. They remain structurally checked,
`external_paraphrase` records and are never promoted to trusted evaluation
data automatically.

## Generation and validation

`SyntheticConfig` controls count, seed, paraphrases per target, expression
depth, top-level rule count, temporal nesting, byte limit, numeric range,
tiers, rule/operator families, pieces/groups, and tier/rule weights. Recipes
construct structured expressions rather than substituting arbitrary text. All
nine top-level rule families are supported.

The tiers are basic, intermediate, temporal, and compositional. Temporal text
explicitly distinguishes individual plies, future SELF turns, triggering
turns, optional `BEFORE` events, inclusive deadlines, and complete blocks.

Validation covers AST construction, parse/type validation, canonical round
trips, byte/depth limits, duplicates, and basic contradiction/redundancy
checks. This is not a satisfiability proof. Suitable stateless examples may
also carry evaluator-backed legal-move fixtures.

## Commands

The former `synthetic-demo-v4` outputs are preserved under
`artifacts/nlp/.archive/`. Use a fresh directory for any new generated output:

```powershell
.\.venv\Scripts\python.exe -m chess_app.nlp generate-synthetic `
  --count 150 --seed 2026 --paraphrases-per-target 3 `
  --output artifacts\nlp\synthetic-generated-new

.\.venv\Scripts\python.exe -m chess_app.nlp validate-dataset `
  --input artifacts\nlp\synthetic-generated-new

.\.venv\Scripts\python.exe -m chess_app.nlp dataset-report `
  --input artifacts\nlp\synthetic-generated-new

.\.venv\Scripts\python.exe -m chess_app.nlp inspect-dataset `
  --input artifacts\nlp\synthetic-generated-new --limit 5

.\.venv\Scripts\python.exe -m chess_app.nlp split-dataset `
  --input artifacts\nlp\synthetic-generated-new --protocol unseen-structures `
  --seed 2026 --output artifacts\nlp\synthetic-split-new
```

Use `generate-synthetic --dry-run` for a no-write preview. `--config` accepts a
JSON object matching `SyntheticConfig`; explicit CLI values override it.
Outputs use exclusive creation and never overwrite existing datasets.

For canonical use, open registry submenu option 11. Existing synthesizer rows
are validated and ingested with their meanings, recipes, variants, run IDs,
and ancestry. Human-seeded selection only reuses exact-grammar paraphrases or
same-structure parameter variants already rendered by these recipes. Grammar
structures without safe recipe output are reported as unsupported and are not
approximated.

## Split protocols

- `unseen-wording`: meanings overlap intentionally; exact wording does not.
- `unseen-parameters`: parameter-signature groups are held out together.
- `unseen-combinations`: rule/operator combinations are held out.
- `unseen-structures`: parameter-abstract AST structures are held out.

All protocols prevent exact-text leakage. All except unseen wording prohibit
canonical-target overlap. Splits are deterministic and include hashes and
overlap audits. They load through the existing `load_prepared` and FLAN-T5
training path without reformatting.

## Extending the generator

Add each atomic recipe as a typed AST plus exact English meaning, assign its
operator family/tier, and add specialized rule wording only when generic
condition framing is insufficient. New recipes must pass canonical,
provenance, split, actor, and temporal-wording tests.

Reviewed Chess Simp annotations remain separate canonical data. Synthetic
records must never be relabeled as collected or human-reviewed. Curated
ambiguous/unsupported records remain the correct negative examples; invalid
generation attempts are discarded rather than mislabeled as unsupported.

Known limitations: semantic sanity catches only obvious contradictions, most
records lack complete-game witnesses, controlled templates are less varied
than natural corpora, and external paraphrases still require semantic review.
