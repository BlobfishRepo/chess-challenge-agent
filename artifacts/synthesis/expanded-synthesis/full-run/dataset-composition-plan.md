# Future dataset composition

Use one immutable expanded-synthesis release with target, family, generator, and tier metadata. That organization records each wording once and keeps fundamental contrastive members in the same population as other fundamentals. Separate overlapping contrastive and fundamental releases would increase the risk of repeated sampling and cross-release leakage.

Use the union of eligible expanded training rows and the unchanged Generic Core training population for the shuffled baseline. Define future curriculum stages by metadata filters over the same immutable release. Keep lower tiers eligible during later stages. Save manifests and sampling configuration for every stage and compare with a matched-update shuffled control.

Keep the 216-target paraphrase export as a review queue. Prioritize the 72 singleton targets first. For selected actor, piece-role, polarity, logic, comparison, quantified and temporal families, give every member one matched framing and one independently worded alternative. Preserve actor, modality, board observation time and temporal boundaries. Two requested items per target are an upper bound and allow up to 432 proposals for review. Reject near-duplicates and assess whether each wording adds useful variation before registration and split assignment.

After wording review, run parser, static, reward-machine, tokenizer and holdout checks on the enriched batch. Preview registry ingestion again, then seek authorization for registration and publication. Review local feasibility flags before a dataset is released, especially compound opening objectives.
