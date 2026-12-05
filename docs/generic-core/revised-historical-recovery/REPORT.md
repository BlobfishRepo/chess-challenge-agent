# Generic Core historical recovery under the revised policy

The revised audit found **347 provisional recovery examples spanning 90 additional challenge identities**, compared with 40 examples and 13 identities in the earlier audit. It examined 591 distinct registered examples across all splits of DS000001–DS000007, plus one registry paraphrase outside those releases. Release memberships retain their original split labels. Release totals in the machine-readable summary overlap.

| Disposition | Examples |
|---|---:|
| Canonical or alternate translations | 192 |
| Paraphrases | 155 |
| Semantic or grammar correction queue | 16 |
| Previously unsupported or ambiguous, worth reassessing | 19 |
| Excluded for active Core overlap | 11 |
| Redundant, superseded, or otherwise ineligible | 199 |

The human-approval inventory is a subset of the first two rows. It contains 309 examples. The other 38 carry historical approval evidence. Treat all counts as provisional pending exact-wording review, particularly for machine-checked paraphrases. Runtime compilation, grammar equality, and historical review metadata cannot establish wording equivalence. The audit triaged available notes, assumptions, external triggers, canonical-target agreement, and selected actor, deadline, and wording ambiguities. It did not manually adjudicate every recovered wording.

## Protection and identity

Core validation and test are the active evaluation sources identified in the dataset ledger. The audit compared challenge and ancestor IDs, root IDs, example and text-variant IDs, source-variant ancestry, normalized Unicode wording, and parsed grammar identity. Grammar identity ignores top-level ordering and repeated identical rules. It does not establish logical equivalence between structurally different grammars. Each exclusion lists the matching Core examples. Historical release and pilot split labels are archival metadata under this policy. The recovery universe is the seven registered releases and the additional registry paraphrase scan.

Distinct normalized wordings can share a target grammar and remain eligible, including paraphrases of already represented challenges. The audit kept derived variants with distinct target and wording pairs. Membership and annotation records in the inventories expose provenance, including unresolved historical origins. Canonical counts below include non-paraphrase alternate wordings.

## Prospective composition

| Metric | Core training + existing candidates | With provisional recovery |
|---|---:|---:|
| Examples | 107 | 454 |
| Challenge identities | 107 | 197 |
| Root families | 106 | 191 |
| Canonical grammars | 107 | 197 |
| Canonical or alternate examples | 106 | 298 |
| Paraphrases | 1 | 156 |
| Compound grammars | 15 | 19 |

The expanded pool contains 108 identities rooted in collected challenges, 50 in registered synthetic generation, 30 in manually authored Core-audit material, five user-authored identities, and four with unresolved historical origin. The baseline includes flagged existing Generic Core candidates. The combined figure assumes the recovery queue clears review.

| Top-level rule | Unique grammars containing it |
|---|---:|
| FORBID | 114 |
| ACHIEVE | 34 |
| AT_END | 18 |
| WHEN | 10 |
| WITHIN | 8 |
| WITHIN_AFTER | 7 |
| BEFORE | 5 |
| SEQUENCE | 4 |
| EACH_BLOCK | 4 |

There are 178 single-rule grammars. The summary gives all 44 function counts by grammar and by example. All 44 appear, but repeated wording increases example frequency without adding structures. FORALL still appears in only one grammar. Prioritize recurring and ordered obligations, quantified board-state conditions, and compositions that pair a history-dependent trigger with a new event or board condition. Useful contrasts include global plies versus a player's turns, trigger versus response, first occurrence versus repeated events, and SELF versus OPP versus bilateral scope.

## Review and compatibility

EX000506 and EX000510 require confirmation of deadline units and whether “piece” includes pawns. EX000513 checks the response square of origin against the prior destination, so “on the same column” needs a decision about origin versus destination. EX000502 restricts SELF despite unqualified queen wording. EX000089 and its later counterpart EX000522 encode the Q&A trigger as a forbidden move. Review event prevention as a possible interpretation of that challenge.

Among the unsupported leads, EX000070 and EX000117 can be reconsidered with board queries and quantifiers. EX000419 and EX000453 warrant review with current defense and attack predicates. EX000466 can be reconsidered with previous-turn lookup and a formal distance definition. Some leads remain partial. EX000001 has observable landing events, but exact fidelity would also require the display changes and a change of game rules. Repeated-move and per-piece obligations need separate checks for history horizon and persistent identity.

Token counts use the cached native FLAN-T5-small tokenizer and a copy extended with the repository's grammar vocabulary. They include the status prefix and tokenizer-added end token. Byte counts use the compact UTF-8 grammar. Zero provisional recovery examples exceed 384 tokens in either tokenizer or 512 grammar bytes.

## Expansion and enforcement

Prioritize the recovery review before commissioning the previous 75–100 example batch. Start with roughly 25–40 new canonical challenges focused on compound temporal rules, quantified board states, and perspective or deadline contrasts. Recount after the review because the 454-example projection depends on 309 examples awaiting human approval.

In `chess_app/nlp/composition.py`, `protect_holdouts` already adds Core validation and test. Future Generic Core callers need to omit retired historical and pilot split specifications, explicitly pass any designated active evaluation collection, and preserve fresh validation inputs as holdouts for their own training run. Check the automatic specialized-training validation rule against active designation if those releases are introduced. Add a regression check that historical split membership alone permits recovery while Core family, normalized wording, variant lineage, and canonical-grammar matches still block it. The relocated consolidation command transcript records the older policy for reproducibility.

The adjacent JSON files contain the six exclusive disposition inventories, the overlapping human-approval queue, and the machine-readable summary.
