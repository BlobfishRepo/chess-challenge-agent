# CH000981 historical synthetic investigation

**Resolution.** The user selected mandatory SEQUENCE. EX001010 / AN001008, EX001011 / AN001009, and EX001012 / AN001010 replace the three prospective examples through annotation supersession. The revised wording variants link to their original variants, and the original examples still resolve to their pinned wording and grammar. EX001013 / AN001011 supplies the additional paraphrase and fulfills the restored target in the 50-target batch. The other 49 targets remain pending. The prospective combined pool contains 723 examples. [Resolution record](CH000981-resolution.json)

EX000181, EX000182 and EX000183 share one impossible target. The archived v4 generator records all three under meaning `meaning:1b9840d94fcfddbd`, seed 2026, target index 48, tier 3. The recipe is `sequence:logical_and:actor_castle+actor_castle+actor_distance`. The two paraphrases prepend “Required” and “Formal challenge requirement” to the same conditional wording. The archive supplies no independent intent evidence or evaluator fixture for this target.

The historical generator sampled two actor-scoped castling events and joined them with a same-ply AND. Only one player moves on a ply. Its SEQUENCE renderer also introduced the conditional “if … occur,” while the runtime requires every milestone by finalization. The recoverable event structure is that both players' castles precede a long opponent move. The recipe supplies no precedence between the castles and leaves mandatory versus conditional completion unresolved.

## Proposed alternatives

Use historical event predicates to recognize the second castle regardless of player order. Exclude castling from the long-move predicate explicitly. The king travels two squares during castling, so counting the opponent's castle as the long move would make it a premature or simultaneous milestone.

```text
CHALLENGE(SEQUENCE(AND(EVER_OCCURRED(AND(EQ(ACTOR(T),SELF),CASTLE(T))),EVER_OCCURRED(AND(EQ(ACTOR(T),OPP),CASTLE(T)))),AND(EQ(ACTOR(T),OPP),NOT(CASTLE(T)),GT(DISTANCE(FROM(T),TO(T)),1))))
```

**Mandatory wording.** Both players must castle, in either order. After both castles, your opponent must make a non-castling move of more than one square, measured by the larger change in rank or file. Your opponent may not make such a non-castling move before both players have castled.

This preserves the generator's choice of SEQUENCE. If the conditional wording should control instead, replace the outer `SEQUENCE` with `BEFORE` and use the following wording.

**Conditional wording.** Your opponent may make a non-castling move of more than one square only after both players have castled, in either order. Measure distance by the larger change in rank or file. Neither castling nor the long non-castling move is independently required.

Neither replacement has been applied. The archived semantics do not resolve which of these two completion policies was intended.

## Verification and quarantine

Both drafts parsed, passed static validation and compiled. Fourteen assertions on linked legal-move traces checked both castling orders, rejection before either castle or after only one castle, and the distinction at termination with missing milestones. Both drafts had no normalized target duplicates in the registry or candidate pool and no active Core overlap by family, wording, or normalized grammar.

The targeted scan checked 160 registered historical synthetic examples from 50 root families, covering all 150 archived v4 source examples. It tracked direct SELF/OPP contradictions through Boolean AND/OR, checked next-SELF and terminal actor constraints, and checked SEQUENCE wording for the generator's conditional phrasing and explicit optionality. Only CH000981 matched. The scan covers these failure patterns rather than general feasibility or semantic agreement.

All three examples are out of the current prospective inventories, leaving 669 Generic Core candidate rows and 719 combined examples with Core training. EX000181's paraphrase export entry was withdrawn, leaving 49 targets. The [machine-readable investigation](CH000981-investigation.json) preserves the quarantined rows, original provenance, both draft targets, test traces, and withdrawn export entry. The historical datasets, annotations and original wordings were preserved.
