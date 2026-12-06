# NLP experiment index

Start with the [alternative model investigation](alternative-model-investigation/REPORT.md) for the proposed next pilot. The [post-expansion audit](post-expansion-audit/REPORT.md) summarizes the persistent translation errors, and the [Expanded Synthesis training plan](expanded-synthesis/finalization/training-plan.md) documents the historical baseline setup.

| Experiment | Report | Evidence and reproduction inputs |
|---|---|---|
| Alternative pretrained models | [Shortlist and pilot plan](alternative-model-investigation/REPORT.md) | [Candidate comparison](alternative-model-investigation/candidate-comparison.csv) |
| Conservative IR pilot | [Matched results](conservative-ir-pilot/REPORT.md) | [Checkpoint metrics](conservative-ir-pilot/checkpoint-comparison.csv) and [paired predictions](conservative-ir-pilot/prediction-comparison.csv) |
| Grounding and IR feasibility | [Findings](grounding-ir-feasibility/REPORT.md) | [Grounding and representation metrics](grounding-ir-feasibility/summary.json) and [round trips](grounding-ir-feasibility/round-trip-results.json) |
| Natural-language adaptation | [Matched results](natural-language-adaptation/REPORT.md) | [Checkpoint metrics](natural-language-adaptation/checkpoint-comparison.csv) and [sampling breakdown](natural-language-adaptation/summary.json) |
| Constrained beam search | [Results](constrained-beam-diagnostic/REPORT.md) | [Predictions, timings, and scripts](../../artifacts/nlp/review-evidence/constrained-beam-diagnostic/) |
| Post-expansion comparison | [Results](post-expansion-audit/REPORT.md) | [Paired predictions, probes, and detailed analysis](../../artifacts/nlp/review-evidence/post-expansion-audit/) |
| Expanded Synthesis publication | [Release and training preflight](expanded-synthesis/finalization/REPORT.md) | [Split manifest, registry reference, and ingestion record](../../artifacts/nlp/review-evidence/expanded-synthesis/finalization/) |
| Expanded synthesis generation | [Infrastructure](expanded-synthesis/REPORT.md) and [full run](expanded-synthesis/full-run/REPORT.md) | [Preview](../../artifacts/nlp/review-evidence/expanded-synthesis/) and [full run](../../artifacts/nlp/review-evidence/expanded-synthesis/full-run/) |
| Initial error audit | [Results](next-stage-audit/REPORT.md) | [Prediction errors and planning notes](../../artifacts/nlp/review-evidence/next-stage-audit/) |
| Grammar-aware debugging | [Report and probes](grammar-aware-debugging/REPORT.md) | Stored alongside the report |

The evidence directories retain the detailed working notes and machine-readable outputs. The reports above are the entry points for decisions and commands.
