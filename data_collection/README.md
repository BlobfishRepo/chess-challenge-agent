# Chess Challenge Data Collection

This project currently provides five phases of a data-collection pipeline for
natural-language chess challenges:

1. A Chrome/Chromium extension for manually collecting YouTube sources.
2. A Python CLI for acquiring approximately the first 60 seconds of raw,
   timestamped transcript from those sources.
3. A deterministic Python CLI that mechanically joins transcript segments into
   rough, human-readable challenge records.
4. An interactive batch reviewer for manually cleaning and including, excluding,
   or deferring pending challenges.
5. A one-way, deterministic export of the canonical challenge dataset to a
   shared Google Sheets worksheet.

It does not use an LLM or automatically rewrite, classify, or validate challenges;
validation occurs only through the Phase 4 human review.

## Project structure

```text
data/                         Shared dataset interface at the repository root
data_collection/
    README.md                 Data-collection documentation
    extension/                Manifest V3 browser extension
    inbox/                    Drop location for collected URL text files
    main.py                   Central menu and full-pipeline orchestration
    terminal.py               Shared terminal presentation helpers
    scripts/                  Independently runnable phase CLIs
    pipeline/                 Reusable stage implementations
        transcript_pipeline/  Parsing, storage, and replaceable backends
    tests/                    Offline unit tests
    requirements.txt          Runtime dependency
    google_sheets.example.json  Safe local configuration template
```

All data-collection tooling lives under `data_collection/`. The root-level
`data/` directory remains separate so later collection and chess agent/model
code can share the same canonical dataset without depending on one another.

## Load the extension

1. Open `chrome://extensions` in Chrome (or the equivalent page in another Chromium browser).
2. Turn on **Developer mode**.
3. Click **Load unpacked** and select this repository's
   `data_collection/extension` directory.
4. Pin **Chess Challenge URL Collector** to the toolbar.

## Collect videos

1. Open the popup and turn on **Collection mode**.
2. Browse YouTube normally. Each standard `/watch?v=...` visit is recorded, including YouTube's in-page navigation.
3. Previously known videos appear with desaturated thumbnails and a small
   **COLLECTED** badge on channel, search, home, and recommendation cards.
4. Return to the popup to view the current export-buffer count and videos.
5. Use **Export TXT**. It opens the browser's normal Save As dialog; select this
   project's `data_collection/inbox/` directory.

Video IDs are used for deduplication. URLs are canonicalized to `https://www.youtube.com/watch?v=VIDEO_ID`, so playlist, timestamp, and tracking parameters do not create duplicates. Turning collection mode on while already viewing a video records it too.

## Extension storage and transfer

Mode and records are stored in the browser profile with `chrome.storage.local`,
surviving tab closures and browser restarts. Nothing is uploaded. TXT files
contain one canonical YouTube URL per line, matching the inbox import format.
The extension uses Chromium's user-initiated Save As picker; it has no
unrestricted filesystem access and does not hardcode a destination.

The extension keeps two separate collections:

- `videos`: the current batch waiting to be exported;
- `knownVideoIds`: persistent marking history.

Recording a video adds it to both. Clearing requires a second confirming click
and clears only the export buffer; known history and visual markings remain.
Existing buffered records are merged into known history automatically when the
updated extension is loaded.

Use **Import Known Videos** to merge a `.txt` file containing watch URLs,
parameterized YouTube URLs, `youtu.be` URLs, or raw video IDs. Imports are
additive and deduplicated by video ID. Open YouTube pages update when storage
changes; dynamic cards loaded while scrolling are processed in debounced batches.

## Central CLI

From the repository root, run:

```powershell
python data_collection/main.py
```

The numbered menu provides:

```text
1. Import collected sources (DONE)
2. Acquire transcripts
3. Extract rough challenges
4. Export known video IDs for extension
5. Review/clean challenges
6. Clean up challenge category
7. Edit a specific challenge
8. Export to Google Sheets
9. Show dataset status
10. Settings
11. Run data collection pipeline
12. Run full pipeline
13. Exit
14. Synchronize reviewed challenges to central registry
15. Import AI-reviewed challenge CSV
```

The completed import entry is shown in muted text. Acquire transcripts,
extract rough challenges, review/clean challenges, and export to Google Sheets
are highlighted in bold green as the primary workflow actions in interactive
terminals, distinct from the cyan title styling.

The menu calls the same reusable functions as the individual phase scripts; it
does not maintain a separate implementation.

Option 6 selects either challenges already flagged for oversight or pending AI
cleanup proposals. Option 15 imports the one-off CSV format documented in
[`inbox/README.md`](inbox/README.md); imported rows remain pending until they
are explicitly verified through option 6.

### Main program workflow

See [Data-collection workflow](WORKFLOW.md) for a Mermaid diagram of the central
CLI, persistent datasets, human-review paths, and external integrations.

Interactive terminal output uses restrained ANSI colors for headings and
success/warning/error prefixes. Redirected output automatically remains plain
text. Set the standard `NO_COLOR` environment variable to disable colors
explicitly.

## Install Python dependencies

Python 3.10 or newer is recommended. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r data_collection/requirements.txt
```

The dependencies include
[`youtube-transcript-api`](https://github.com/jdepoix/youtube-transcript-api)
for captions and the official Google API Python client/authentication libraries
for Sheets export. Caption retrieval uses an undocumented YouTube endpoint, so
transient blocking or future YouTube changes are possible.

## Import collected sources

Copy one or more `.txt` files into `data_collection/inbox/`. Files may contain:

- canonical or parameterized `youtube.com/watch?v=...` URLs;
- `youtu.be/...` URLs; or
- bare 11-character YouTube IDs, one per line.

The extension's **Export TXT** output can be saved directly into the inbox. Run
the import independently with:

```powershell
python data_collection/scripts/import_sources.py
```

Files are processed in filename order. URLs are canonicalized and deduplicated
by video ID against both prior files and `data/sources.json`. Only new records
are appended, with `status: "pending"`. Each successfully imported text file is
deleted only after the updated source dataset has been atomically saved. A file
that cannot be decoded, parsed, or saved is retained. Files containing no valid
sources are also retained for inspection.

The import command also regenerates `data_collection/known_videos.txt` from all
valid records in `data/sources.json`.

## Synchronize known videos back to the extension

Generate the file explicitly with central CLI option 4 or:

```powershell
python data_collection/scripts/export_known_videos.py
```

The deterministic output is `data_collection/known_videos.txt`, with unique
video IDs sorted and written one per line. Open the extension popup, click
**Import Known Videos**, and select this file. Python intentionally does not
modify browser storage or generated extension source files directly.

The intended large-scale loop is:

```text
Browse and collect videos
→ Export TXT to data_collection/inbox/
→ Run the data collection pipeline
→ Regenerate data_collection/known_videos.txt
→ Import known_videos.txt into the extension when synchronization is needed
→ Continue browsing with known videos visibly marked
```

## Acquire transcripts (Phase 2)

After importing the extension's TXT file into `data/sources.json`, run:

```powershell
python data_collection/scripts/acquire_transcripts.py --input data/sources.json
```

Useful options:

```text
--output data/raw_transcripts.json  Raw transcript destination (the default)
--seconds 20                    Initial audio/caption acquisition window
--all-segments                  Keep all segments in that window (default: first 3 for Whisper)
--reprocess                     Replace existing successful records
--min-delay 5                   Minimum randomized video-request delay
--max-delay 10                  Maximum randomized video-request delay
--max-requests 25               Override the configured per-cycle limit
--captions-only                 Explicitly use captions instead of Whisper
```

Video requests are spaced by a randomized delay and each acquisition cycle stops at the
configured video limit (25 by default). The number of cycles is configurable;
`-1` runs until a cycle makes no progress. On HTTP 403, acquisition waits 30
seconds and retries once, then halts if the retry also receives HTTP 403.
Whisper audio transcription is attempted
first. Caption fallback is disabled by default and is attempted after Whisper
failure only when enabled in Settings. Normal
acquisition retains the first three non-empty Whisper segments (or the first
non-empty caption segment), using a conservative 20-second opening window. The
segments keep their timestamps; `acquisitionWindow` records the requested
window and `timeRange` describes the retained material.

Successful transcripts and source status are saved atomically after every
video. Audio and caption blocking are handled independently. If audio access is
blocked and captions are enabled, Phase 2 probes captions once and can continue caption-only; a caption
IP block stops the run immediately. Existing successful transcripts are skipped
and are not regenerated merely because the preferred method changed.

The CLI accepts both the extension's wrapper object containing `videos` and a
legacy plain list of video records. Existing fields are preserved. A record
without a status defaults to `pending`, so older extension exports remain
compatible.

Each source has one of these statuses:

- `pending`: eligible for processing, including a prior failed attempt
- `processed`: a raw transcript was stored successfully
- `excluded`: intentionally retained but always skipped

To exclude a video, set its `status` to `excluded` in `data/sources.json`.
Failures remain pending and gain a `lastError` object. This permits a later run
to retry transient failures. Invalid records are reported and left unchanged.

Raw results are stored separately in `data/raw_transcripts.json`. Each unique
video ID has at most one record containing the canonical URL, caption
method, language metadata when available, requested time range, acquisition
time, and timestamped segments. Writes are atomic. A normal rerun skips existing
results; `--reprocess` replaces them rather than appending duplicates.

## Extract rough challenges (Phase 3)

After transcript acquisition, run:

```powershell
python data_collection/scripts/extract_rough_challenges.py
```

The defaults are equivalent to:

```powershell
python data_collection/scripts/extract_rough_challenges.py `
  --input data/raw_transcripts.json `
  --sources data/sources.json `
  --output data/challenges.json
```

Phase 3 performs no network requests and requires no additional dependencies.
For each non-excluded transcript it:

- joins segment text with spaces;
- normalizes repeated whitespace;
- removes standalone caption-only markers such as `[Music]` and `[Applause]`;
- retains all other speech from the acquired window, including gameplay or
  boilerplate after the challenge statement.

New records receive the next unused stable ID (`CH000001`, `CH000002`, and so
on), `challengeText: null`, `reviewStatus: "pending"`, `isValidated: false`,
and `needsOversight: false`. Older records without `needsOversight` behave as
false and do not require migration. The source video ID is stored as `sourceVideoId` so reruns
can reliably avoid duplicates. Existing IDs are never renumbered.

A normal rerun skips videos already represented in `data/challenges.json`. Use
`--reprocess` to refresh only their `roughText` and source provenance without
changing IDs or overwriting future human-edited `challengeText` and
`isValidated` fields. Excluded sources are always skipped. Malformed transcript
records produce warnings while remaining records continue processing.

`data/raw_transcripts.json` is treated as read-only provenance by Phase 3 and
is never replaced or modified.

## Review and clean challenges (Phase 4)

Run the batch reviewer independently with:

```powershell
python data_collection/scripts/review_challenges.py
```

Only records whose `reviewStatus` is `pending` are shown. Records without this
field are treated as pending for compatibility with Phase 3 output. For each
record, the CLI displays its challenge ID, complete word-wrapped `roughText`,
and source URL, then asks for exactly two review values:

1. The human-written final `challengeText` (no automatic rewriting occurs).
2. A status: press Enter (or enter `1`) for included, `2` for excluded, `3`
   for pending, `5` for oversight, or `9` to remove the challenge.

Enter `:redo` at the cleaned-text prompt to flag the challenge for oversight
immediately and skip the status prompt. Choosing `5` at the status prompt also
flags it and preserves cleaned text entered just before it. Both choices leave
the current review status unchanged and advance to the next challenge.

The resulting rules are:

- **Included:** cleaned text is required, `reviewStatus` becomes `included`, and
  `isValidated` becomes `true`.
- **Removed:** the challenge record is deleted without renumbering any other
  challenge. Its source is retained but marked `excluded`, preventing Phase 3
  from recreating the challenge. The raw transcript remains available as
  provenance.
- **Excluded:** text may be blank; `isValidated` is true only when cleaned text
  was supplied.
- **Pending:** any entered draft is saved, but `isValidated` remains false and
  the record is offered again on a later run.

Every completed decision is atomically saved before the next challenge is
displayed. Enter `:quit` at the cleaned-text prompt, `q` at the status prompt,
or press Ctrl+C to stop without losing previously completed reviews. Phase 4
never changes `roughText`, source metadata, or challenge IDs.

`needsOversight` is independent of review status, so included and excluded
records can remain flagged. Central menu option 6 reviews every flagged record,
including validated records. It can reacquire approximately 60 seconds with
Whisper or explicitly with captions, edit cleaned text and review status
together using the normal review interaction, resolve the flag,
keep it flagged and continue, or quit safely. Successful reacquisition replaces
the transcript and `roughText` but preserves human `challengeText`, status, and
validation; failures leave the prior transcript and challenge unchanged.
Pressing Enter in the oversight action menu marks the current issue resolved
and continues, making that the fast default after checking or repairing it.
The primary oversight actions—Whisper regeneration, combined text/status editing,
and resolving oversight—are highlighted in bold green. Explicit caption
regeneration is always available here, independent of the automatic-fallback
setting.

## Export to Google Sheets (Phase 5)

`data/challenges.json` remains the canonical dataset. Export is strictly
one-way: the tool never reads spreadsheet rows back into JSON.

### Google Cloud and spreadsheet setup

1. Create or select a project in the
   [Google Cloud console](https://console.cloud.google.com/).
2. Open **APIs & Services > Library**, find **Google Sheets API**, and enable it
   for that project.
3. Open **IAM & Admin > Service Accounts**, create a service account, and note
   its email address. No interactive end-user OAuth client is required.
4. Open the service account, choose **Keys > Add key > Create new key > JSON**,
   and download the key. Treat it as a secret.
5. Create or open the target spreadsheet. Click **Share**, add the service-account
   email from the key's `client_email` field, and grant it **Editor** access.
6. Copy the spreadsheet ID from its URL—the text between `/d/` and `/edit`.

Keep the key under the ignored `data_collection/credentials/` directory or
another secure location. Never commit or share it.

### Local configuration

Copy the safe template:

```powershell
Copy-Item data_collection/google_sheets.example.json `
  data_collection/google_sheets.local.json
```

Edit the ignored local file:

```json
{
  "spreadsheetId": "YOUR_SPREADSHEET_ID",
  "credentialsPath": "credentials/google-sheets-service-account.json",
  "worksheetTitle": "Challenges"
}
```

Relative credential paths are resolved from `data_collection/`. Both the local
configuration and `data_collection/credentials/` are ignored by Git.

Environment variables can be used instead:

```powershell
$env:CHESS_SHEETS_SPREADSHEET_ID = "YOUR_SPREADSHEET_ID"
$env:GOOGLE_APPLICATION_CREDENTIALS = "C:\secure\google-service-account.json"
$env:CHESS_SHEETS_WORKSHEET = "Challenges" # optional
```

Environment variables take precedence over local configuration.

### Run the export

Choose option 8 in the central CLI or run:

```powershell
python data_collection/scripts/export_google_sheets.py
```

The exporter includes every pending, included, and excluded challenge with
these columns:

```text
Challenge ID | Challenge Text | Review Status | Source | Source URL
```

Records without `reviewStatus` export as `pending`. Rows are sorted by stable
Challenge ID. `roughText` stays only in the canonical JSON and is intentionally
omitted from the collaboration sheet. Each run clears and replaces the
generated worksheet contents, so it cannot append duplicate rows. The header is
bold and frozen. If the configured worksheet does not exist, it is created.

## Run the data-collection-only pipeline

Choose option 11 in the central CLI to run only the automatic collection stages:

1. Import all available inbox files.
2. Acquire only missing transcripts.
3. Create only missing rough challenge records.
4. Regenerate `known_videos.txt` as part of source import.

It then stops without starting interactive review or Google Sheets export.

## Run the full pipeline

Choose option 12 in the central CLI. It runs, in order:

1. Import all available inbox files.
2. Acquire only missing transcripts.
3. Create only missing rough challenge records.
4. Start the pending challenge reviewer.
5. Export the current challenge dataset to Google Sheets.

The existing idempotency checks remain active, so already processed sources,
transcripts, and challenge records are skipped rather than regenerated. If the
reviewer is quit early, all prior review decisions remain saved and the current
partially reviewed dataset is still exported.

## Local Whisper transcription

Whisper is the preferred Phase 2 method. Install its dependencies with:

```powershell
python -m pip install -r data_collection/requirements-stt.txt
```

The requirements include a bundled FFmpeg executable through
`imageio-ffmpeg`, so a separate system FFmpeg installation is not required.
Temporary audio is deleted after each attempt. Whisper records use the
`audio_whisper` method and the same timestamped segment schema as captions.
The reliable default is CPU with INT8 computation; compatible CUDA systems can
opt in with `--whisper-device cuda` and an appropriate compute type.

## Targeted challenge editing

Choose central CLI option 7 and enter a challenge ID such as `CH000013`. The
editor opens records regardless of review status and keeps its normal interface
focused on `challengeText`, `reviewStatus`, and `needsOversight`. Transcript
repair lives in the dedicated oversight workflow.

## Settings

Central menu option 10 controls machine-specific preferences. Settings are
stored in ignored `data_collection/settings.local.json`; the tracked
`settings.example.json` documents the schema. YouTube caption fallback defaults
to OFF, and the maximum transcript cycle size defaults to 25. The maximum must
be a positive integer. `transcriptAcquisitionCycles` defaults to `-1` (unlimited
while progress is being made) and also accepts positive integers. This local
file is persistent user configuration and must not be treated as disposable.

## Dataset status

Choose central CLI option 9 to inspect the current JSON files without modifying
them. The report shows source/transcript/challenge totals, transcript methods,
validation, review, and independent oversight counts, plus lightweight duplicate/orphan consistency
checks. Records without `reviewStatus` count as pending.

## Tests

Parsing, atomic storage, import deletion safety, deduplication, transcript
upserts, exclusions, resume/reprocess behavior, and all Phase 4 review outcomes
and deterministic Sheets synchronization are tested without network access:

```powershell
python -m unittest discover -s data_collection/tests -v
node --test data_collection/extension/tests/collector.test.js
```

## Limitations

- Only YouTube watch URLs containing a `v` parameter are collected. Shorts, embeds, and non-YouTube sites are outside Phase 1.
- Data is local to the browser profile and is not shared between profiles or machines.
- If YouTube changes its title markup, URL collection still works; only the optional title may be unavailable.
- Caption acquisition depends on YouTube's undocumented caption endpoint. Private,
  deleted, age-restricted, captionless, or temporarily blocked videos are
  recorded as errors and remain available for review or retry.
