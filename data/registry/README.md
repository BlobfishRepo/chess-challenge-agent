# Authoritative challenge registry

The JSONL files in this directory are generated and maintained by the central
registry modules. They are authoritative for identity and linkage. Do not
allocate IDs by editing legacy datasets.

Use `python nlp_data/main.py`, option 11. Migration is available as a dry-run
before applying. See `docs/CHALLENGE_REGISTRY.md` for entity and workflow
details.

New annotations are append-only revisions and create explicit training-example
links. Dataset releases store registry IDs; challenge text and grammar remain in
the central registry instead of being duplicated into new canonical releases.
Legacy artifact datasets remain historical compatibility evidence.

Registry submenu option 10 accepts reviewed annotation batches as JSON or
JSONL. It performs a dry run first and records stable batch/import provenance;
see `docs/CHALLENGE_REGISTRY.md` for the row format and correction rules.
