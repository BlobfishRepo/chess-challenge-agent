# Generic Core candidate consolidation

The candidate inventory contains 411 registered examples and one provisional NLP-only entry. It includes 190 translations and all 155 paraphrases from the revised recovery pool. The other two provisional historical translations were handled by the explicit correction decisions. Across the registered candidates, 405 annotations were retained unchanged. The user's bulk acceptance is recorded at the inventory level. Individual annotation review records retain their historical status.

| Challenge | Registry outcome |
|---|---|
| CH000002 | AN000746 replaces AN000511 and checks the response destination file. |
| CH000099 | AN000747 replaces AN000502 and applies the queen restriction to both actors. |
| CH000125 | AN000748 replaces AN000522 and checks the post-move board from SELF's second move onward. |
| CH000133 | AN000749 replaces AN000556 with a valid material-ordering expression. |
| CH000249 | AN000750 registers the existing translation protecting all own queens. |
| CH000282 | AN000751 adds independent two-knight completion. The original identity is preserved, and TV001449 links to the clarified canonical wording as its historical predecessor. |

CH000092 uses the existing AN000555, which preserves castling and excludes the king from the checkmate prerequisite. CH000131 uses AN000557 with 20-ply blocks. The conflicting 10-ply row remains recorded historically. The other retain decisions use the existing annotations. CH001032 and CH001036 use their pinned Core interpretations once Core is included in the prospective pool. Their conflicting historical rows are excluded.

The exclusion inventory records 11 active Core overlaps, four duplicate normalized wording and target pairs, two CH000093 source exclusions, two conflicts with pinned Core targets, five conflicts with other selected targets, one retired ten-ply target, one invalid historical grammar, and the CH000238 deferral. Historical release membership is recorded on both candidate and excluded rows. Checks used root and challenge ancestry, variant and example IDs, normalized wording, and parsed grammar identity. The registry currently contains no separately designated evaluation collection.

CH000253 remains in the inventory as an NLP-only candidate. Its six BEFORE rules parse and compile at 354 native tokens, 336 grammar-aware tokens, and 602 serialized bytes. The current shared TranslationResult contract enforces 512 bytes both when registering annotations and when constructing standard NLP targets. A future NLP-path change is required before this row can be registered and used by that pipeline. CH000238 remains deferred under the 384-token output policy.

| Scope | Examples | Challenge identities | Root families | Canonical grammars |
|---|---:|---:|---:|---:|
| Registered Generic Core candidates | 411 | 156 | 151 | 156 |
| With Core training and the NLP-only candidate | 462 | 204 | 198 | 204 |

The combined prospective pool has 22 compound grammars. FORBID occurs in 118 grammars and 305 examples. All nine rule families and all 44 registered functions appear. The summary provides full distributions and dispositions for all 23 correction rows.

Grammar parsing, static validation and reward-machine construction were checked for retained targets. Registry integrity passed before and after applying changes. Targeted assertions checked diagonal destination versus origin matching, both queen-move actors, the second SELF move and subsequent opponent moves, equal-value minor captures, castling and checkmate material prerequisites, the twentieth-ply block boundary, opponent en passant, and two-knight completion and ordering. The grammar, reward-machine and registry regression selection passed all 43 tests. Dataset and approval ledgers were verified byte-for-byte across the write.
