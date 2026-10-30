# Authoritative challenge registry

The JSONL files in this directory are generated and maintained by the central
registry modules. They are authoritative for identity and linkage. Do not
allocate IDs by editing legacy datasets.

Use `python nlp_data/main.py`, option 11. Migration is available as a dry-run
before applying. See `docs/CHALLENGE_REGISTRY.md` for entity and workflow
details.
