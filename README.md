# Data Detectives: Crack the Superstore Mess

Python solution for a Kaggle community competition: clean 20,500 messy retail orders, answer 40 questions, repair missing values and estimate monthly sales. No machine learning, just pandas, NumPy and SciPy.

## What it does

| Part | Weight | Approach |
|------|--------|----------|
| A: 40 insight questions | 60% | Drop exact duplicates, treat `N/A` / `?` / `--` / blank as missing, normalise region and category spellings, take `abs(quantity)`, parse 3 date formats, then answer with pairwise deletion (no imputation) |
| B: repair 1,200 missing cells | 25% | `sales = quantity x unit_price x (1 - discount)` (exact on complete rows); `profit = sales x median(profit/sales)` per sub-category and discount level |
| C: sales for Jan-Jun 2023 | 15% | Log-linear trend plus month-of-year seasonality on repaired monthly totals |

## Setup

```bash
git clone https://github.com/<your-username>/superstore-data-detectives.git
cd superstore-data-detectives
pip install -r requirements.txt
```

## Data

The competition data is not included in this repo (it is subject to the competition rules). Download `train.csv`, `questions.csv` and `sample_submission.csv` from the Kaggle "Data" tab and place them in the project folder.

## Run

```bash
python solve_superstore.py
```

This prints cleaning checks (unmapped values, unparsed dates, repair accuracy) and writes `submission.csv` with 1,246 rows.

## Project layout

```
solve_superstore.py   # full pipeline: clean -> answer -> repair -> forecast -> submission.csv
requirements.txt
README.md
```

## Notes

- Q06 counts every distinct raw region string (spaces and case included).
- The Part B profit check is measured on rows that already have profit, so it is optimistic.
- Part C is the least certain part: a few months in 2022 spike sharply.
