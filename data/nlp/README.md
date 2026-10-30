# NLP data catalog

Semantic challenge identity, text variants, annotations, training examples,
dataset releases, and artifact provenance are centralized in `data/registry/`.
This directory retains the NLP discovery catalog and local interactive state.

This directory is the centralized index for NLP data; it does not duplicate the
underlying records. Original collection data remains under `data/`, editable labels
remain under `annotations/`, and reproducible derivatives and experiment evidence
remain under `artifacts/nlp/`. `catalog.json` declares authority, classification, and
lifecycle. Runtime annotation resume state may be written to the ignored/local
`state/` directory by the data manager.

See `docs/NLP_DATA_MIGRATION_INVENTORY.md` for the migration decision and mapping.
