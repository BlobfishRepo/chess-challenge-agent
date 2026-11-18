# Candidate review packet

Open `review.csv` to inspect all 580 proposed wordings alongside their source
text, exact grammar, source identity, structural status and possible issues.
The candidate index is one-based within each source record. Record your
decision and comments in the blank `review_decision` and `review_notes`
columns; these are notes only and do not approve, import, or alter a registry.

`accepted_pending_review` means that the candidate passed structural and
duplicate checks. It does not mean it is semantically correct. Rows marked
`not_accepted_see_report` were rejected by those checks; consult
`report.json` for the source ID and rejection reason. All 580 rows, including
unflagged rows, need human semantic review before they can be used.

The original source export requested three wordings, but the supplied file
contains four per source. `four-request-export.json` and
`converted-response.json` are a new matching exchange for all four; the
original batch identity is preserved in `report.json`. The
`structurally-accepted-pending.json` file contains 504 drafts, still pending
review. Retain the original source batch and export in
`artifacts/datasets/paraphrase-preparation/` to maintain provenance. No LLM call or registry
import was performed by preparing this packet.
