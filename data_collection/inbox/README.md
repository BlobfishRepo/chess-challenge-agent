# Source import inbox

Place one or more `.txt` files containing YouTube watch URLs, `youtu.be` URLs,
or bare 11-character video IDs here. The importer processes files in filename
order and deletes each file only after `data/sources.json` has been saved
successfully. This README is ignored by the importer.

## One-off AI cleanup CSV import

Option 15 of `python data_collection/main.py` reads `.csv` files from this
directory without affecting the existing `.txt` source import. A CSV is removed
only after all of its rows pass validation and any proposal changes are saved
atomically. Invalid CSVs remain in the inbox for correction. Repeated proposal
imports are safe.

The header must be exactly:

```csv
challenge_id,proposed_text,decision,reason
CH000013,"Do not capture with pawns.",include,"Cleaned transcript wording"
CH000014,"",exclude,"The clip contains no challenge"
CH000015,"Possible wording",oversight,"Needs source-video review"
```

`decision` must be `include`, `exclude`, or `oversight`. IDs must already exist
in `data/challenges.json`. Imports create pending proposals only: they never
change `roughText`, validate a challenge, or replace an existing validated or
excluded decision. Review proposals through option 6, category 2.
Press Enter in that reviewer to verify the displayed proposal as-is and continue.

