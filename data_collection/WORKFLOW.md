# Data-collection workflow

This diagram reflects the current behavior of `python data_collection/main.py`.
The main collection and review path runs down the center. Dashed arrows lead to
supporting operations that can be selected independently from the menu.

```mermaid
flowchart TD
    Start([python data_collection/main.py]) --> Menu{{Numbered menu}}

    Extension[[Browser extension]] -->|Export TXT| Inbox[/inbox/*.txt/]
    Menu --> Import([1. Import collected sources])
    Inbox --> Import
    Import --> Sources[(data/sources.json)]

    Settings[(settings.local.json<br/>captions OFF; max 25 by default)] --> Acquire
    Sources --> Acquire([2. Acquire transcripts<br/>Local Whisper primary<br/>Caption fallback only when enabled])
    YouTube[[YouTube]] --> Acquire
    Acquire --> Transcripts[(data/raw_transcripts.json)]

    Transcripts --> Extract([3. Extract rough challenges])
    Extract --> RoughChallenges[(data/challenges.json<br/>rough challenges)]

    RoughChallenges --> Review([5. Review/clean pending challenges])
    Human{{Human reviewer}} --> Review
    Review --> ReviewedChallenges[(data/challenges.json<br/>updated in place)]
    ReviewedChallenges --> SheetExport([8. Export to Google Sheets])
    SheetExport --> Sheets[[Google Sheets]]

    Sources -.-> Known([4. Export known video IDs<br/>also runs after import])
    Known --> KnownFile[/known_videos.txt<br/>import into extension/]

    ReviewedChallenges -.-> Oversight([6. Review flagged challenges<br/>60-second transcript repair<br/>Preserves human review fields])
    ReviewedChallenges -.-> Edit([7. Edit one challenge<br/>Text, status, oversight flag])

    ReviewedChallenges -.-> Status([9. Show dataset status<br/>Read-only summary of all three JSON files])
    Menu -.-> SettingsMenu([10. Settings])
    SettingsMenu --> Settings
```
