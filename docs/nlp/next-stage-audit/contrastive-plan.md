# Contrastive supervised-data plan

Generate contrasts from typed structures first, then render each member with templates that explicitly lexicalize the changed field. A family record should contain `family_id`, changed dimension, base typed structure, member IDs, expected single AST edit, render template/version, and split group. Validation assignment must be family-disjoint; paraphrases of a family stay together.

Priority dimensions from observed errors are: SELF/OPP/bilateral; mover/captured piece; require/prohibit; check/capture and AND/OR/NOT; FROM/TO; file/rank/square/color/distance; exact/at-least/at-most and constants; BEFORE/WHEN/WITHIN/WITHIN_AFTER; history/no-history; EXISTS/FORALL; attacked/defended; top-level FORBID/ACHIEVE/AT_END; and one-rule/two-rule composition.

Start with **120–180 families**. Use 2–4 semantic members per family and 1–2 controlled paraphrases per member, approximately **400–700 examples**. Allocate about 25% actor scope, 20% mover/captured role, 15% polarity/top rule, 15% logic, 10% spatial role, 10% numeric/quantifier and 5% temporal/history. Rebalance after measuring family-level error reduction.

Single-factor generation should assert that canonical ASTs differ only in the nominated slot. Multi-factor families should be a later stress tier and enumerate a small factorial grid, not arbitrary permutations. Renderers must preserve number, actor, polarity, and attachment; automated round-trip metadata checks cannot prove English fidelity, so sample human review remains necessary.

Ordinary supervised training is the first experiment. A custom contrastive loss is not justified until supervised families demonstrate that the model can learn the distinctions and a held-out family evaluation shows remaining ranking confusion.

