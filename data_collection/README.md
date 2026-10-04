# Chess Challenge Data Collection

This project currently provides two phases of a data-collection pipeline for
natural-language chess challenges:

1. A Chrome/Chromium extension for manually collecting YouTube sources.
2. A Python CLI for acquiring approximately the first 60 seconds of raw,
   timestamped transcript from those sources.

It does not identify, rewrite, normalize, or classify challenges.

## Project structure

```text
data/                         Shared dataset interface at the repository root
data_collection/
    README.md                 Data-collection documentation
    extension/                Manifest V3 browser extension
    scripts/                  Transcript acquisition CLI
    transcript_pipeline/      Parsing, storage, and replaceable backends
    tests/                    Offline unit tests
    requirements.txt          Runtime dependency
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
3. Return to the popup to view the count and videos.
4. Use **Copy URLs** for a newline-separated list or **Export JSON** to download
   `sources.json`.

Video IDs are used for deduplication. URLs are canonicalized to `https://www.youtube.com/watch?v=VIDEO_ID`, so playlist, timestamp, and tracking parameters do not create duplicates. Turning collection mode on while already viewing a video records it too.

## Storage and export

Mode and records are stored in the browser profile with `chrome.storage.local`, surviving tab closures and browser restarts. Nothing is uploaded. Exports contain `schemaVersion`, `source`, `exportedAt`, and a `videos` array. Each video contains `videoId`, canonical `url`, `collectedAt`, a best-effort optional `title`, and a `pending` processing status.

Clearing requires a second confirming click and removes videos only, leaving the mode setting unchanged.

## Install transcript acquisition

Python 3.10 or newer is recommended. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r data_collection/requirements.txt
```

The only runtime dependency is
[`youtube-transcript-api`](https://github.com/jdepoix/youtube-transcript-api).
It retrieves manual or automatically generated YouTube captions without an API
key. It uses an undocumented YouTube endpoint, so transient blocking or future
YouTube changes are possible.

## Acquire transcripts

Place the extension export at `data/sources.json`, then run:

```powershell
python data_collection/scripts/acquire_transcripts.py --input data/sources.json
```

Useful options:

```text
--output data/transcripts.json  Raw transcript destination (the default)
--seconds 60                    Opening time range to retain
--reprocess                     Replace existing successful records
```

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

Raw results are stored separately in `data/transcripts.json`. Each unique video
ID has at most one record containing the canonical URL, caption/STT method,
language metadata when available, requested time range, acquisition time, and
timestamped segments. Writes are atomic. A normal rerun skips existing results;
`--reprocess` replaces them rather than appending duplicates.

## Local speech-to-text fallback

Caption acquisition and local speech-to-text use separate interfaces in
`transcript_pipeline/backends.py`. When captions are unavailable, the pipeline
calls `LocalSpeechToTextBackend.transcribe(source, limit_seconds)`. Phase 2
includes an explicit unconfigured implementation, so the source remains pending
with a useful error until a local audio/STT backend is supplied. Audio download
and a heavyweight transcription model are intentionally not bundled yet.

## Tests

The parsing, atomic storage, upsert, status, exclusion, resume, and reprocess
behavior is tested without network access:

```powershell
python -m unittest discover -s data_collection/tests -v
```

## Limitations

- Only YouTube watch URLs containing a `v` parameter are collected. Shorts, embeds, and non-YouTube sites are outside Phase 1.
- Data is local to the browser profile and is not shared between profiles or machines.
- If YouTube changes its title markup, URL collection still works; only the optional title may be unavailable.
- Caption acquisition depends on YouTube's undocumented caption endpoint. Private,
  deleted, age-restricted, captionless, or temporarily blocked videos are
  recorded as errors and remain available for review or retry.
