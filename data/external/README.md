# External data — human baseline

This directory holds the **human** random-number distribution that the ChatGPT
results are compared against.

## Expected file

`veritasium_human_data.csv` — a pre-aggregated, per-number count of human
responses.

| Column | Type | Description |
| --- | --- | --- |
| `number` | int | A value from 1 to 100. |
| `count`  | int | How many humans picked that number. |

The transform and stats stages read this file by these exact column names. If
the file is absent, both stages still run and emit the ChatGPT side only.

## ⚠️ Provenance & licensing — action required

The human dataset originates from Veritasium's ~200,000-response collection.
**Before committing this file, confirm its licensing and attribution terms.**

- If the underlying data may be redistributed: commit it and cite the source
  here (URL, retrieval date, author).
- If it may **not** be redistributed: commit only the aggregated `number,count`
  counts (which are facts, not the original dataset) and link to the source.

Code in this repo is MIT-licensed; this dataset is tracked under its own terms,
recorded here. Do not silently re-host restricted data.

Fill in once confirmed:

- **Source:** _TODO_
- **Retrieved:** _TODO_
- **Terms:** _TODO_
