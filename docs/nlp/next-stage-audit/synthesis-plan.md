# Fundamental synthesis plan

The existing deterministic stack already provides typed AST builders, quota profiles, templates, parser/static validation, provenance/run IDs, registry ingestion, release manifests, holdout protection, tokenizer limits, and reward-machine validation. Reuse these. Extend profile enumeration and renderers; do not bypass registry identity checks or mutate Core examples.

| Family | Existing coverage assessment | Missing targets / extension | New semantic targets | Wordings/target |
|---|---|---|---:|---:|
| Actor scope | SELF strong; OPP/bilateral imbalanced | same predicate across SELF/OPP/either/both; scoped builder | 45–60 | 2–3 |
| Mover vs captured type | functions exist; role confusion common | paired `TYPE(MAN(T))`/`CAPTURED_TYPE(T)` templates for six types/groups | 50–70 | 2–3 |
| Event polarity | capture/check/castle covered individually | require/prohibit and OR/AND minimal pairs | 35–50 | 2–3 |
| Special moves | castle/en-passant/checkmate sparse in simple forms | side-neutral and actor-specific atomic profiles | 20–30 | 2 |
| Origin/destination | FROM/TO available | squares, file/rank/color, same wording frames with one role changed | 45–60 | 2–3 |
| Geometry | typed distance/delta builders exist | equality/inequality and threshold ladders without temporal nesting | 35–50 | 2 |
| Numeric/counting | comparison/count functions exist | exactly/at least/at most and constants 1–5 | 35–50 | 2 |
| Material/board state | MANS/count/attacked/defended exist | atomic existential/universal and vacuity-aware end states | 35–50 | 2 |
| Basic logic | AND/OR/NOT supported | two-atom truth-structure families with fixed actor | 30–45 | 2–3 |
| Basic temporal/history | rules/builders exist | before/after, within, within-after, previous/ever-occurring with one event pair | 40–55 | 2 |
| Compound rules | supported but scarce | two independent simple rules after components are mastered | 15–25 | 1–2 |

Total recommendation: **350–500 genuinely distinct targets**, yielding **700–1,100 wordings**. Count a target as new only when canonical typed structure changes, not when piece names or prose slots are permuted without instructional value. Cap repetitive constant/piece instantiations, use coverage quotas, and measure subtree-signature novelty.

Feasibility risks include invalid/vacuous quantified board states, grammar byte/token limits, unsupported reward-machine combinations, and accidental overlap with protected identities. Every proposal must preserve challenge/variant lineage, NLP-only eligibility, normalized wording uniqueness, active holdouts, parser/static validation, serialization constraints, and reward-machine compatibility.

