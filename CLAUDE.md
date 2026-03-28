# CLAUDE.md — AI Assistant Guide for Crawler_Real_Estate

## Project Overview

This is a Taiwan real estate data pipeline written in Python. It downloads, merges, filters, and analyzes official government transaction price registration data (實價登錄 — Real Price Registration) from Taiwan's Ministry of Interior Land Department.

**Single entry point:** `Real_estate.py`

---

## What the Code Does (Three Phases)

### Phase 1 — Download (`real_estate_crawler`)
- Fetches quarterly CSV files from `https://plvr.land.moi.gov.tw/DownloadSeason`
- Year range: 103–108 (Taiwan calendar = 2014–2019 AD)
- Seasons: 1–4 (Q1–Q4)
- Cities covered:
  - `A` = Taipei (台北), `F` = New Taipei (新北), `E` = Kaohsiung (高雄) → transaction type `A`
  - `H` = Taoyuan (桃園), `B` = Taichung (台中) → transaction type `B`
- Files saved to `./real_estate/<year>_<season>_<city>_lvr_land_<type>.csv`
- Encoding: `utf-8-sig` (UTF-8 with BOM for Excel compatibility)
- Skips download if file already exists

### Phase 2 — Merge (`add_df_column`, `find_csv_filenames`)
- Reads all CSVs from `./real_estate/`
- Combines into a single `pandas.DataFrame`
- Normalizes data:
  - Fills NaN with `0`
  - Converts Chinese numeral floor counts (e.g. 十三層) to integers via `trans()`
  - Cleans `construction to complete the years` column (removes `-` and `/`)
  - Adds `df_name` column (source filename)
- Outputs: `df_all.csv`

### Phase 3 — Filter & Calculate
- Filter criteria:
  - `total floor number >= 13`
  - `building state` contains `住宅大樓` (residential high-rise)
  - `main use` contains `住家用` (residential use)
- Outputs filtered data to `filter.csv`
- Calculates:
  - Total transaction count (`tot_case_cnt`)
  - Total parking spaces (parsed from `transaction pen number` field)
  - Average transaction price in NTD (`tot_case_price_avg`)
  - Average parking space price in NTD (`car_real_tot_price_avg`)
- Outputs statistics to `count.csv`

---

## Running the Script

```bash
python Real_estate.py
```

Requires internet access for Phase 1. Phases 2 and 3 can run on previously downloaded data.

---

## Dependencies

No `requirements.txt` exists. Install manually:

```bash
pip install pandas requests
```

Standard library modules used: `os`, `csv`, `time`, `re`, `os.listdir`

**Known issue:** `DataFrame.append()` is deprecated in pandas >= 2.0. Use `pd.concat()` if upgrading pandas.

---

## File Structure

```
Crawler_Real_Estate/
├── Real_estate.py          # Main script (only source file)
├── README.md               # Chinese documentation of the workflow
├── CLAUDE.md               # This file
├── data/
│   ├── count.csv           # Output: statistics summary
│   └── filter.csv.zip      # Output: filtered transaction data (compressed)
└── real_estate/            # Auto-created by script; holds raw CSVs
    └── *.csv
```

**Generated outputs** (not committed):
- `real_estate/*.csv` — raw downloaded files (~240 files for full range)
- `df_all.csv` — merged DataFrame
- `filter.csv` — filtered transactions
- `count.csv` — summary statistics

---

## Key Functions

| Function | Signature | Purpose |
|---|---|---|
| `real_estate_crawler` | `(year, season, files_name, txn_type)` | Downloads one CSV from government API |
| `find_csv_filenames` | `(path_to_dir, suffix=".csv")` | Lists CSV files in a directory |
| `replaceMultiple` | `(OldString, Replaces, NewString)` | Batch string replacement utility |
| `add_df_column` | `(SN, mypath, filenames)` | Reads one CSV, normalizes it, returns DataFrame |
| `trans` | `(s)` | Converts Chinese numerals to integers (e.g. `二十三` → `23`) |

---

## Data Source

- **URL pattern:** `https://plvr.land.moi.gov.tw/DownloadSeason?season=<year>S<season>&fileName=<city>_lvr_land_<type>.csv`
- Returns HTTP 200 with error text `系統發生錯誤` when data is unavailable — the script checks for this string explicitly.

---

## Encoding Convention

All CSV outputs use `utf-8-sig` (UTF-8 with BOM). This ensures Chinese characters display correctly when opened in Microsoft Excel on Windows.

---

## No Tests / No CI

There are no unit tests, integration tests, or CI/CD pipelines. When modifying the script, manually verify:
1. Download completes without errors for a single year/season/city
2. `df_all.csv` column types match expected (`float` for price columns)
3. `count.csv` outputs reasonable numbers

---

## Conventions to Follow

- **Do not change the output encoding** from `utf-8-sig` — it is intentional for Excel compatibility.
- **Do not remove the `skiprows=1`** in `pd.read_csv` — the government CSV has a header row followed by a units row that must be skipped.
- **The `while` loop in `real_estate_crawler` is intentionally a single-iteration loop** (it uses `break`) — it was written as a "download once if not exists" guard, not a retry loop.
- Column names in the DataFrames are in English (translated from Chinese originals) — keep them consistent.
- The `trans()` function only handles numbers up to 9,999. Do not assume it handles larger values.
