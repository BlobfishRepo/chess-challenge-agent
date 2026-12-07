# Coverage before and after expansion

Generic Core training contributes 599 examples and 291 unique normalized targets. The proposed union contains **1,435 examples and 745 unique targets**. The baseline predates the new curriculum tiers and remains unassigned. New tier counts are 217, 90, 122 and 25. See the summary for complete function, top-level rule, constant, scope and co-occurrence distributions at both weighting levels.

| Coverage signal | Generic Core targets / examples | Expanded targets / examples | Combined targets / examples |
|---|---:|---:|---:|
| Actor with mover | 97 / 208 | 129 / 214 | 226 / 422 |
| Actor with captured type | 35 / 65 | 43 / 81 | 78 / 146 |
| Mover with captured type | 15 / 26 | 28 / 55 | 43 / 81 |
| Actor with AND or OR | 218 / 451 | 280 / 499 | 498 / 950 |
| OR | 36 / 89 | 24 / 48 | 60 / 137 |
| NOT | 38 / 83 | 11 / 13 | 49 / 96 |
| FROM | 32 / 88 | 58 / 116 | 90 / 204 |
| TO | 61 / 152 | 70 / 140 | 131 / 292 |
| FILE | 15 / 42 | 36 / 72 | 51 / 114 |
| RANK | 26 / 59 | 52 / 104 | 78 / 163 |
| COUNT_EVENTS | 26 / 39 | 32 / 61 | 58 / 100 |
| EXISTS | 54 / 75 | 33 / 56 | 87 / 131 |
| FORALL | 22 / 28 | 23 / 36 | 45 / 64 |
| PREVIOUS_TURN | 18 / 34 | 5 / 10 | 23 / 44 |
| Compound | 48 / 77 | 25 / 25 | 73 / 102 |

Scope based on symbol presence changes from 116 SELF-only, 60 OPP-only, 85 both symbols and 30 unscoped targets to 265, 199, 122 and 159 in the union. Unscoped event predicates apply to either player. Symbol presence also captures board ownership and should not be interpreted as a direct actor label in mixed expressions.

The expanded targets contribute 271 FORBID, 79 ACHIEVE, 71 AT_END, 19 WITHIN, 19 WITHIN_AFTER and five each of WHEN, SEQUENCE, BEFORE and EACH_BLOCK top-level rules. Actor, role binding and basic geometry receive the largest gains. Logic gains include eight verified AND/OR families. Explicit negation and missing-clause contrasts remain relatively sparse.

Abstracting individual piece types, square coordinates, file letters and numeric literals leaves 26 shapes among 105 endpoint targets, six among 20 displacement targets, three among 27 capture-pair targets, six among 27 mover-role targets, six among 36 logic targets, 15 among 27 comparison targets and six among 26 deadline targets. This diagnostic retains actor and operator differences. The clusters are useful where they form minimal contrasts. More siblings in the largest grids would raise example counts faster than structural diversity.

## Quota shortfalls

| Profile | Target quota | Accepted | Limitation |
|---|---:|---:|---|
| Actor | 78 | 48 | Exhausted the grid after polarity and mover-role profiles reserved shared identities, and registry and holdout checks blocked additional targets |
| Polarity | 20 | 17 | Eleven existing identities and three protected overlaps |
| Mover role | 30 | 27 | Two existing identities and one protected overlap. Ten member diagnostics flagged families without pairwise distinctions, leaving eight complete families of 11 requested |
| Capture pair | 36 | 27 | The current legal-transition fixture pool could not witness every piece-role combination |
| Move group | 12 | 10 | Coverage exclusions in the small grid |

Other target quotas were met. The family totals count only complete groups. Member-level records with the distinguishing-trace rejection reason retain the attempted wording and grammar. Individual eligibility after family failure is recorded independently in the accepted inventory.
