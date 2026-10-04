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

    Sources --> Acquire([2. Acquire transcripts<br/>Local Whisper primary<br/>YouTube captions fallback])
    YouTube[[YouTube]] --> Acquire
    Acquire --> Transcripts[(data/raw_transcripts.json)]

    Transcripts --> Extract([3. Extract rough challenges])
    Extract --> RoughChallenges[(data/challenges.json<br/>rough challenges)]

    RoughChallenges --> Review([5. Review/clean pending challenges])
    Human{{Human reviewer}} --> Review
    Review --> ReviewedChallenges[(data/challenges.json<br/>updated in place)]
    ReviewedChallenges --> SheetExport([7. Export to Google Sheets])
    SheetExport --> Sheets[[Google Sheets]]

    Sources -.-> Known([4. Export known video IDs<br/>also runs after import])
    Known --> KnownFile[/known_videos.txt<br/>import into extension/]

    ReviewedChallenges -.-> Edit([6. Edit/reprocess one challenge<br/>May replace its transcript and rough text<br/>Resets regenerated challenge to pending])

    ReviewedChallenges -.-> Status([8. Show dataset status<br/>Read-only summary of all three JSON files])
```
