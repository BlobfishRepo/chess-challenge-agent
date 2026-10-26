# Why a precise challenge may still be unsupported

These are missing capabilities, not instructions to invent functions in model
targets. The complete labels and source text are in TRANSLATIONS.md.

| Missing capability | Examples | Incorrect approximation to avoid |
| --- | --- | --- |
| Type/location of a captured unit | CH000089 pawn dies; CH000058 queen cannot be captured | Restricting the moving pawn or queen instead of the captured unit |
| Alternative legal moves | CH000019/CH000086 forced captures; CH000118 forced checks | Requiring a capture/check even when none is possible |
| History, counters, persistent identity | CH000002 same file as opponent; CH000104 same unit captures twice | Comparing only the current turn or dropping the temporal condition |
| General board occupancy/attacks/defense | CH000090 king stays in center; CH000128 unprotected captures | Checking only the moving unit's destination or replacing attacks with CHECK(T) |
| Castling rights | CH000083 losing a right to castle | CASTLE(T), which describes the current castle rather than retained rights |
| Engine judgments or opening knowledge | CH000007 blunders; CH000014 best move | Guessing a quality label from material or a move's piece type |
| Clocks, chat, external actions, different games | CH000001 5D changes; CH000015 time; CH000036 chat | Emitting an unrelated legal-move prohibition |
| Unspecified meaning/parameters | CH000008 randomized file; CH000088 rook lift; CH000112 long diagonal | Choosing a file, threshold, or operational definition without support |

Several superficially historical/spatial challenges *can* be translated:
CH000053's first pawn single move is inferable from legal direction and starting
rank, and CH000156's central-box exit is an origin/destination comparison.
Those were labeled executable and checked, rather than rejected by keywords.
