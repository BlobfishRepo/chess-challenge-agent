# Grammar normalization audit

The parser and serializer provide compact structural serialization, not algebraic normalization. Exact match is based on the current meaning/canonical representation and therefore recognizes formatting/serialization normalization, but not reordered commutative operands, reordered independent top-level rules, general alpha-renaming, redundant predicates, or logical rewrites.

Two failed predictions are flagged as potentially equivalent from conservative token/structure inspection; EX000312 is a clear `AND` operand reorder. Thus safe extra normalization could move reported accuracy by at most about 1.6 points pooled (2/127) in this audit, pending manual proof. It does not explain the performance gap.

Recommended secondary normalizer: recursively sort children of `AND` and `OR`; sort demonstrably independent top-level rules; deterministically alpha-rename bound variables by scope; optionally remove exact duplicate operands/rules. Validate types before and after, retain original grammar, and report both historical canonical exact match and normalized structural match.

Do not implement distributive rewrites, implication transformations, temporal-rule reordering, quantifier movement, or unrestricted symbolic equivalence. These interact with binding, temporal semantics and vacuity and would require much more proof for little measured benefit. Prioritize data coverage and contrastive training first.

