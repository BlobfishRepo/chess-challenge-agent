# Semantic grounding and intermediate representation feasibility

Prioritize a short conservative shorthand pilot. Both IR variants preserved the typed AST and constructed reward machines for all 824 distinct translated grammar strings in the audited populations. Conservative shorthand reduced the median Core NLP target from 56 to 47 native tokens. Grouping move predicates raised that median to 49. Performance after training remains an open question.

Text-only grounding produced 82% Core NLP reference precision and 27% recall. It predicted just six of 242 relationship tags, all agreeing with the reference. This favors testing sparse cues later as optional model inputs. Associated oracle tags exceeded the current input limit on 16 of 60 Core NLP examples and provide unusually strong target-identification information.

The audit covers 599 Generic Core and 1,030 Expanded Synthesis training rows and the unchanged validation populations of 67, 114 and 60. Core test membership IDs were used as an exclusion guard. No Core test texts or labels were evaluated. Round-trip scope is limited to the audited populations. The extractor's explicitness and role agreement are reference proxies and have no independent linguistic annotation. The grammar-aware token measurements use the existing augmentation vocabulary, which has no custom IR tokens.

## What the prototypes preserve

Expanded Synthesis training contained 763 occurrences of `ACTOR(T)` and 506 of `TYPE(MAN(T))`. The IR replaces exact current-turn patterns with typed atoms such as `ACTING(SELF)`, `MOVER(PAWN)`, `CAPTURED(KNIGHT)`, `EVENT(CAPTURE)`, `SOURCE_FILE(A)` and `DEST_FILE(A)`. The grouped variant combines an entire AND of move atoms. Fallback expressions keep the authoritative syntax. Expansion, static validation and canonical re-encoding preserve order, scope, optional values and binding.

Grounding uses `GROUNDING_V1` followed by sorted `L1:Key=Value` lexical, `L2:Key=Value` relationship and `L3:Key=Value` structural cues. Associated oracle cues append a child-index path. Text-only extraction abstains on unresolved roles. Generic Core and Expanded Synthesis inventory precision/recall were 82.5%/32.1% and 67.2%/28.0%, respectively. Full oracle inventories distinguish all 60 Core references within validation, but a train-only signature lookup recovered zero exact targets. Path and rule cues expose reference structure and are suitable only for reference-assisted diagnostics.

The typed prefix recognizer would require IR production and EOS extensions. In a lifted representation, slots with free variables or historical turns need explicit binding and time context. Those ideas remain separate from a matched IR pilot. The later [conservative IR pilot](../conservative-ir-pilot/REPORT.md) records the training outcome. [NL2TL](https://arxiv.org/abs/2305.07766), [Semantic Tagging](https://aclanthology.org/2021.findings-emnlp.88/), [Intermediate Representations](https://arxiv.org/abs/2104.07478), [GraFT](https://proceedings.mlr.press/v267/english25a.html), [Coarse-to-Fine Decoding](https://aclanthology.org/P18-1068/).

Evidence includes the [grounding predictions](grounding-evaluation.csv), [representation comparison](representation-comparison.csv), [round trips](round-trip-results.json), and [aggregate metrics](summary.json).

Run from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -B -m scripts.audit_grounding_ir
.\.venv\Scripts\python.exe -B -m scripts.audit_grounding_ir --text 'You cannot capture a knight with a pawn.'
.\.venv\Scripts\python.exe -B -m scripts.audit_grounding_ir --grammar 'CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T))))'
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider tests/test_grounding_ir.py tests/test_grammar.py tests/test_constrained_decoding.py -q
```

The first command generates the CSV and JSON evidence and validates round trips.
