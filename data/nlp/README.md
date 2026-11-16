# NLP data catalog

Semantic challenge identity, text variants, annotations, training examples,
dataset releases, and artifact provenance are centralized in `data/registry/`.
This directory retains the NLP discovery catalog and local interactive state.

This directory is the centralized index for NLP data; it does not duplicate the
underlying records. Original collection data remains under `data/`, centralized
annotation and example identity lives under `data/registry/`, and reproducible
derivatives and experiment evidence remain under `artifacts/nlp/`. The older
editable labels under `annotations/` are preserved as compatibility inputs, not
the primary annotation workflow. `catalog.json` declares authority,
classification, and lifecycle.

See `docs/NLP_DATA_MIGRATION_INVENTORY.md` for the migration decision and mapping.
See `docs/NLP_REGISTRY_PARITY.md` for canonical workflows and retained legacy
compatibility tools. Registry submenu option 11 handles synthetic ingestion and
safe human-seeded recipe selection.
