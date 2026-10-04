# Chess Challenge Collector

Phase 1 of a data-collection pipeline for natural-language chess challenges. The current project provides a Chrome/Chromium extension for manually identifying relevant YouTube videos and exporting their URLs. It does not download videos, transcribe audio, or perform ML processing.

## Project structure

```text
data/                         Shared dataset interface at the repository root
data_collection/
    README.md                 Data-collection documentation
    extension/                Manifest V3 browser extension
    scripts/                  Reserved for later Python processing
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
4. Use **Copy URLs** for a newline-separated list or **Export JSON** for a structured file.

Video IDs are used for deduplication. URLs are canonicalized to `https://www.youtube.com/watch?v=VIDEO_ID`, so playlist, timestamp, and tracking parameters do not create duplicates. Turning collection mode on while already viewing a video records it too.

## Storage and export

Mode and records are stored in the browser profile with `chrome.storage.local`, surviving tab closures and browser restarts. Nothing is uploaded. Exports contain `schemaVersion`, `source`, `exportedAt`, and a `videos` array. Each video contains `videoId`, canonical `url`, `collectedAt`, and a best-effort optional `title`.

Clearing requires a second confirming click and removes videos only, leaving the mode setting unchanged.

## Limitations

- Only YouTube watch URLs containing a `v` parameter are collected. Shorts, embeds, and non-YouTube sites are outside Phase 1.
- Data is local to the browser profile and is not shared between profiles or machines.
- If YouTube changes its title markup, URL collection still works; only the optional title may be unavailable.
