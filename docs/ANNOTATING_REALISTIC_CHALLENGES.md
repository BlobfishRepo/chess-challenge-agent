# Interactive Grammar v1.1 annotation

Start or resume the unreviewed queue with a stable reviewer identifier:

```powershell
python -m chess_app.nlp annotate --input annotations/realistic-v2/labels.json --reviewer YOUR_NAME --reviewed no
```

The session deliberately keeps the normal review loop small:

1. Edit this annotation.
2. Save as human-reviewed and go next.
3. Skip / next.
4. Previous.
5. More options.
0. Return.

Editing asks for a numbered status and then immediately asks for the relevant grammar
or rejection reason. Pasted multiline text ends with `:save`; `:cancel` discards that
text edit. Option 2 validates automatically before saving. Less common operations are
under **More options**.

The advanced VS Code action automatically tries `code --wait`, `code-insiders --wait`,
and standard per-user Windows VS Code installations. `VISUAL`, `EDITOR`, and
`--editor` remain available as overrides.

Numbered actions cover next, previous, go-to-ID, next-unreviewed, statistics, fixtures,
and return. Navigation warns before discarding unsaved draft changes. Resume state is stored beside the input as
`labels.annotation-session.json`. Each save atomically replaces the label file only
after creating a timestamped copy under `.annotation-backups/`. These operational
files are not prepared datasets and can be redirected with `--session` and
`--backup-dir`.

Filters can be combined:

```powershell
python -m chess_app.nlp annotate --reviewer YOUR_NAME --unsupported --reviewed no
python -m chess_app.nlp annotate --reviewer YOUR_NAME --status translated --source VIDEO_OR_ORIGIN
python -m chess_app.nlp annotate --reviewer YOUR_NAME --id CH000003
python -m chess_app.nlp annotate --reviewer YOUR_NAME --requires-v1-1 --reviewed no
```

Parsing is not semantic approval. A record becomes `provenance: human_annotation`,
`review_status: approved`, and `human_reviewed: true` only after explicit save
confirmation. Original IDs, text, hashes, and source metadata are preserved. If the
target changes, the superseded machine target and fixtures remain in
`annotation_history`; stale fixtures are not attached to the replacement meaning.
A complete chess-game witness is not required; existing fixtures can be inspected with
`fixtures` and, when present, remain subject to the dataset validator.

After review, rebuild a new prepared dataset directory (the command refuses to
overwrite an existing artifact):

```powershell
python -m chess_app.nlp prepare --annotations annotations/realistic-v2/labels.json --sources data/challenges.json --seed 2026 --output artifacts/nlp/realistic-v1_1-reviewed
```

For the existing realistic known-wording protocol instead:

```powershell
python -m chess_app.nlp.realistic_data --labels annotations/realistic-v2/labels.json --sources data/challenges.json --output artifacts/nlp/realistic-v1_1-wording
```
