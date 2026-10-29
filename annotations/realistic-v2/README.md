# Realistic labels from the supplied challenges

Open [TRANSLATIONS.md](TRANSLATIONS.md) for the complete text-to-grammar review,
or [labels.json](labels.json) for machine-readable labels and legal-move fixtures.

| Coverage | Count |
| --- | ---: |
| Nonblank attachment lines | 153 |
| User table examples | 8 |
| Distinct texts after linking duplicates | 159 |
| Executable translated texts | 24 |
| Historically unsupported under v1.0 | 114 |
| Need clarification | 21 |
| Independently specified legal-move checks against translated references | 22,792 |

All 134 eligible reviewed repository texts appear in the supplied attachment
and are covered. The other attachment texts are kept as user-provided inputs;
their repository exclusion/eligibility status is not changed. Labels were
written by Codex under the user's explicit request. They are marked
`agent_annotation` / `machine_checked`, **not human approval**.

The formal strings have been migrated to v1.1.0 syntax. The rejection labels
were authored before temporal/history support existed; those statuses are
retained as historical data and require semantic re-review before retraining.

The user's SELF-only CH000111 example is `USER:CH000111`; canonical CH000111
remains global. The user's odd destination-rank set is expanded into OR/EQ
comparisons, since the current parser does not accept literal sets. Unsupported
full challenges were not reduced to weaker partial restrictions.

V2 also checks the castling rook for the non-pawn color-change challenge.
Queenside castling changes that rook's color, while kingside castling does not.
Pawn first-move labels distinguish one-square first moves from later moves and
promotions using legal pawn direction and initial rank.

The [manifest](manifest.json) records input hashes, alias coverage, source IDs,
fixture-check counts, and provenance. Canonical `data/` files were not changed.
All eight supplied table rules were checked separately in
[user-examples-check.json](user-examples-check.json), with the odd-rank set
expanded before compilation.
