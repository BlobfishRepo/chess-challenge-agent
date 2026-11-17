# NLP runtime

This package contains translation contracts, model backends, training,
evaluation, and deterministic grammar-first synthesis. Registry data management
is exposed by `python nlp_data/main.py`; model operations are exposed by
`python -m chess_app.nlp`.

The model CLI intentionally does not contain annotation queues, interactive
review, legacy exports, or dataset materialization. See
`docs/NATURAL_LANGUAGE_PIPELINE.md`.
