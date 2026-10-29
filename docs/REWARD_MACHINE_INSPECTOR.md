# Reward Machine replay inspector

Match-record schema version 2 stores the authoritative Reward Machine state
produced by `ChessGame.snapshot()`. The backend does not reimplement challenge
evaluation for the website, and the frontend does not reconstruct state from
FENs.

## Record fields

- `record_schema_version`: currently `2`.
- `grammar_version`: grammar used to compile the challenge.
- `challenge`: canonical `CHALLENGE(...)` text.
- `challenge_rules`: ordered stable rule IDs, kinds, and canonical expressions.
- `challenge_progress_by_ply`: ordered RM snapshots aligned with replay positions.

For a game with `N` committed plies, `challenge_progress_by_ply` contains
exactly `N + 1` entries. Entry zero is the initial position and entry `p` is
the finalized state after committed ply `p`. Each entry also records its FEN
for alignment verification. Rejected attempts never add entries. If terminal
finalization occurs as part of a committed move, its result is included in that
move's snapshot; it does not create another replay position.

Each rule entry contains its zero-based index, stable `rule_id`, kind,
canonical expression, machine state, display status, status flags, structured
progress object, and transition reward. Tuples are serialized as JSON arrays;
no Python AST or monitor objects enter persisted records. Derived display data,
such as remaining plies for recorded deadlines, is calculated by the backend
at serialization time.

## Frontend synchronization

`GameViewer` passes its existing `ply` cursor to `RewardMachineInspector`. The
inspector selects the record at that same array index and compares it with
index `ply - 1` to identify transitions. This works identically when the user
navigates forward or backward because the comparison is based on recorded
positions, not navigation direction.

Rule-specific rows are rendered from the optional `progress` object. Adding
new metadata therefore generally requires no component change; specialized
transition wording can be added to `rmInspector.ts` when the comparison is
semantically reliable. Expressions are rendered as wrapped text, never HTML.

Records from schema version 1 may omit RM history. The inspector displays an
unavailable-state message and does not attempt to infer historical state from
board positions.
