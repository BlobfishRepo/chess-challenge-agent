# Dataset complexity and coverage comparison

| Population | Examples | Unique grammars | Mean words | Mean native target tokens | Mean AST nodes | Mean depth | Mean predicates | Mean top rules |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Generic Core train | 599 | 291 | 19.66 | 68.26 | 21.49 | 6.08 | 11.10 | 1.15 |
| Generic Core validation | 67 | 19 | 11.75 | 48.75 | 15.09 | 5.84 | 7.73 | 1.04 |
| Core NLP validation | 60 | 60 | 12.03 | 64.78 | 19.60 | 6.17 | 9.75 | 1.10 |

At unique-grammar level, Generic Core validation is a paraphrase-heavy sample (mean multiplicity 7.57); Core validation is entirely one target per row. Training has 291 targets and mean multiplicity 3.14. Consequently example-weighted Generic Core accuracy heavily rewards mastery of repeated targets, while Core measures target generalization.

Class counts are train: 106 fundamental, 168 compositional, 246 temporal, 64 quantified, 15 compound; Generic validation: 28, 29, 8, 2, 0; Core: 9, 9, 24, 14, 4. Core is shorter in words than training but substantially denser in unseen grammar identities and quantified/compound coverage. “Core is simpler” is therefore false under structural novelty and semantic composition, even though some surface measures are smaller.

Actor coverage also differs. Training has 247 SELF, 130 OPP, 129 bilateral and 93 implicit/variable rows. Generic validation is 51 SELF, 3 OPP, 4 bilateral and 9 implicit/variable. Core is 48 SELF and 12 bilateral. The low number of isolated OPP/bilateral validation patterns and the 45 actor/scope error occurrences motivate deliberately balanced contrasts.

Function combinations matter more than marginal functions. The failures frequently contain functions already seen during training but use them in a new role or attachment: `TYPE(MAN(T))` versus `CAPTURED_TYPE(T)`, `FROM` versus `TO`, actor equality inside versus outside a disjunction, and history predicates bound to the wrong event. `function_signature` in the CSV exposes exact multiset combinations; future coverage reports should add ordered subtree signatures and require minimum counts per high-priority pair/triple.

Nearest-neighbor analysis is included per row. High structural overlap with failure suggests unfamiliar composition or wording; low structural overlap suggests concept/combination novelty; low lexical but high structural overlap suggests paraphrase transfer. These measures do not prove causation and should be supplemented with subtree edit distance in implementation.

Accuracy by class: Generic validation fundamental 53.6%, compositional 24.1%, quantified 0%, temporal 62.5%; Core fundamental 22.2%, compositional 11.1%, quantified 0%, compound 0%, temporal 25.0%. Small denominators and target repetition prevent causal claims, but quantified and compound challenges are unambiguously weak.

