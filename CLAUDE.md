# CLAUDE.md

## Project

Research project on temporal drift in Bangla news headline classification, using the Potrika dataset.

## Data rules

- Never modify, move, or delete anything under `data/raw/`. Treat it as read-only.
- Processed data goes in `data/processed/`.
- The raw data is several GB, so when reading a CSV, load only the columns you need (for example, `pd.read_csv(path, usecols=[...])`).
- Save every CSV with `encoding="utf-8-sig"` so Bangla text displays correctly in Excel.

## Layout

- Scripts go in `scripts/`, numbered in the order they run: `01_`, `02_`, ...
- Tables and figures for the paper go in `results/`.
