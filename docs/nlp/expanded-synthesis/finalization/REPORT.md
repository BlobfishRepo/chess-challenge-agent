# Expanded Synthesis finalization

[Training plan](training-plan.md) · [Split, review, and publication evidence](../../../../artifacts/nlp/review-evidence/expanded-synthesis/finalization/)

The inbox contained 432 proposed paraphrases for 216 source targets. The export batch, source IDs, grammar hashes and source text hashes matched. The inbox file was preserved. Its response envelope was adapted to the existing paraphrase importer after verification.

| Review outcome | Wordings |
|---|---:|
| Accepted as supplied | 279 |
| Accepted after wording correction | 29 |
| Rejected as duplicate or near-duplicate | 101 |
| Rejected for semantic inconsistency or ambiguity | 23 |
| Deferred for underlying target issues | 0 |

The wording review retained the original AST for every decision. Fifteen nominal capture phrases could refer to either the capturing piece or the captured piece. Eight “give check with” phrases could omit discovered checks, while the corresponding rules constrain the moving piece and check on the same move. Corrections clarified trigger phrasing, role wording, and which action belongs inside a recurring block. Board-state wording retained post-move timing and empty-collection qualifications where applicable. Consequently, 59 contrastive families gained new wordings. Thirty-one of those received equal numbers of new wordings across members. Normalized duplicate filtering and semantic rejection explain the uneven coverage elsewhere.

The enriched batch has 1,144 wordings over the original 454 targets. Its primary source IDs and all 101 contrastive families remain intact. Generated annotations retain machine-checked status. Local fixtures provide evidence about rule behavior under selected conditions. They do not establish complete-game reachability.

Published **Expanded Synthesis (DS000010)** after the in-memory ingestion dry run validated all 1,144 new rows and zero reuses. The two existing warnings concern duplicate variants TV000137 and TV001408 and the unparseable legacy annotation AN000128. No new warnings appeared. The split manifest maps each proposal, its parent and family, and its registered example, challenge, root, variant and annotation IDs.

The release has 1,030 training examples and 114 validation examples, with 416 and 38 distinct targets respectively. Its validation membership is an automatic NLP holdout. Combined composition produced **1,629 training examples and 241 validation examples** across Generic Core (67), Expanded Synthesis (114), and Core NLP (60), with zero deduplicated rows. Existing release membership and the Core 50/10/10 agent split were preserved.

The published split replayed identically. Registry and prepared-reference composition yielded identical training hashes, and the trainer's tokenizer preflight validated all 1,629 training and 241 validation rows. Both composition paths enforce Expanded Synthesis validation protection.

The focused suite passed 115 tests with zero failures or skips. Two additional tests passed for wording review and transitive family grouping. The training plan preserves the previous Core NLP checkpoint-selection criterion and uses fresh Base weights. No model training or checkpoint inference was executed.
