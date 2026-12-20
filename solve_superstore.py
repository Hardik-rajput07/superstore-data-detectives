"""Data Detectives: Crack the Superstore Mess
Put train.csv, questions.csv, sample_submission.csv next to this script and run:
    python solve_superstore.py
Outputs submission.csv. Needs pandas, numpy, scipy.
"""
import difflib
import numpy as np
import pandas as pd
from scipy import stats

MISSING = {"N/A", "?", "--", ""}

# ---------------------------------------------------------------- load
raw = pd.read_csv("train.csv", dtype=str, keep_default_na=False)
sample = pd.read_csv("sample_submission.csv", dtype=str, keep_default_na=False)

# Q06 is computed on the raw strings (exact spellings, spaces and case kept)
q06_all = raw["region"].nunique()
q06_nomissing = raw.loc[~raw["region"].str.strip().isin(MISSING), "region"].nunique()

n_dups = int(raw.duplicated().sum())            # Q02
df = raw.drop_duplicates().copy()


# ---------------------------------------------------------------- clean
def to_num(s):
    s = s.str.strip().where(~s.str.strip().isin(MISSING))
    return pd.to_numeric(s, errors="coerce")


for c in ["quantity", "unit_price", "discount", "sales", "profit"]:
    df[c] = to_num(df[c])

n_neg_qty = int((df["quantity"] < 0).sum())     # Q05
df["quantity"] = df["quantity"].abs()


def canon_map(canon, extra):
    lookup = {k.lower(): v for k, v in canon.items()}
    lookup.update(extra)
    keys = list(lookup)

    def f(x):
        x = str(x).strip().lower()
        if x in lookup:
            return lookup[x]
        m = difflib.get_close_matches(x, keys, n=1, cutoff=0.6)
        return lookup[m[0]] if m else np.nan
    return f


region_f = canon_map({r: r for r in ["East", "West", "Central", "South"]},
                     {"e": "East", "w": "West", "c": "Central", "s": "South",
                      "est": "East", "wst": "West", "centrl": "Central", "sth": "South"})
cat_f = canon_map({c: c for c in ["Technology", "Furniture", "Office Supplies"]},
                  {"tech": "Technology", "furn": "Furniture", "office": "Office Supplies",
                   "os": "Office Supplies", "t": "Technology", "f": "Furniture"})
df["region"] = df["region"].map(region_f)
df["category"] = df["category"].map(cat_f)
print("Unmapped region:", df["region"].isna().sum(), "| unmapped category:", df["category"].isna().sum())
print(df["region"].value_counts(dropna=False).to_dict())
print(df["category"].value_counts(dropna=False).to_dict())


def parse_dates(s):
    s = s.str.strip()
    out = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    for fmt in ("%d-%b-%Y", "%B %d, %Y"):
        m = out.isna()
        out[m] = pd.to_datetime(s[m], format=fmt, errors="coerce")
    return out


df["order_date"] = parse_dates(df["order_date"])
print("Unparsed dates:", df["order_date"].isna().sum())
df["year"] = df["order_date"].dt.year
df["month"] = df["order_date"].dt.month
df["ym"] = df["order_date"].dt.to_period("M")

# ---------------------------------------------------------------- Part A
ans = {}


def pair(a, b):
    return df[[a, b]].dropna()


ans["Q01"] = df["order_id"].nunique()
ans["Q02"] = n_dups
ans["Q03"] = int(df["sales"].isna().sum())
ans["Q04"] = int(df["profit"].isna().sum())
ans["Q05"] = n_neg_qty
ans["Q06"] = q06_all  # check questions.csv wording: if blanks/N/A shouldn't count use q06_nomissing
ans["Q07"] = round(df["discount"].mean(), 4)
ans["Q08"] = df["quantity"].median()
ans["Q09"] = df["customer_id"].nunique()
ans["Q10"] = df.loc[df["year"] == 2021, "order_id"].nunique()
ans["Q11"] = df.groupby("region")["profit"].sum().idxmax()
ans["Q12"] = df.loc[df["region"] == "Central", "sales"].sum()
ans["Q13"] = df.groupby("category")["sales"].sum().idxmax()
ans["Q14"] = df.loc[df["category"] == "Technology", "profit"].sum()
ans["Q15"] = int(df.groupby("year")["sales"].sum().idxmax())
ans["Q16"] = int(df.groupby("month")["sales"].sum().idxmax())
ys = df.groupby("year")["sales"].sum()
ans["Q17"] = (ys[2022] / ys[2021] - 1) * 100
ans["Q18"] = df[(df["category"] == "Furniture") & (df["region"] == "South")]["order_id"].nunique()
ans["Q19"] = df.loc[df["category"] == "Office Supplies", "sales"].mean()
ans["Q20"] = df.groupby("region")["discount"].mean().idxmin()

dp = pair("discount", "profit")
ans["Q21"] = dp["discount"].corr(dp["profit"])
ans["Q22"] = dp["discount"].corr(dp["profit"], method="spearman")
sp = pair("sales", "profit")
ans["Q23"] = sp["sales"].corr(sp["profit"])
s = df["sales"].dropna()
ans["Q24"] = s.mean()
ans["Q25"] = s.median()
ans["Q26"] = s.std(ddof=1)
ans["Q27"] = s.skew()
q1, q3 = s.quantile(0.25), s.quantile(0.75)
iqr = q3 - q1
ans["Q28"] = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
ans["Q29"] = dp["discount"].cov(dp["profit"])
lr = stats.linregress(sp["sales"], sp["profit"])
ans["Q30"] = lr.slope
ans["Q31"] = lr.rvalue ** 2
ans["Q32"] = df.groupby("region")["profit"].std().idxmax()

monthly = df.groupby("ym")["sales"].sum()
ans["Q33"] = str(monthly.idxmax())
cat_year = df.groupby(["year", "category"])["sales"].sum()
for q, y in zip(["Q34", "Q35", "Q36", "Q37"], [2019, 2020, 2021, 2022]):
    ans[q] = cat_year.loc[y].idxmax()
ans["Q38"] = monthly[pd.Period("2022-12")]
ans["Q39"] = monthly[[pd.Period("2022-10"), pd.Period("2022-11"), pd.Period("2022-12")]].mean()
ans["Q40"] = int((monthly.diff().dropna() > 0).sum())

# ---------------------------------------------------------------- Part B: repair
d = df.copy()
sub_disc = d.groupby("sub_category")["discount"].median()
d["disc_f"] = d["discount"].fillna(d["sub_category"].map(sub_disc)).fillna(d["discount"].median())

# discount can be backed out of sales when sales is known
back = 1 - d["sales"] / (d["quantity"] * d["unit_price"])
d["disc_f"] = np.where(d["discount"].isna() & back.between(0, 0.5), back.round(2), d["disc_f"])

formula = d["quantity"] * d["unit_price"] * (1 - d["disc_f"])
known = d["sales"].notna() & d["discount"].notna()
print("Sales formula median abs rel. error on complete rows:",
      float(((formula[known] - d.loc[known, "sales"]).abs() / d.loc[known, "sales"]).median()))

d["sales_f"] = d["sales"].fillna(formula)
d["sales_f"] = d["sales_f"].fillna(d.groupby("sub_category")["sales"].transform("median"))

d["dbin"] = (d["disc_f"] * 20).round() / 20
ok = d["sales"].notna() & d["profit"].notna() & (d["sales"] > 0)
d["ratio"] = np.where(ok, d["profit"] / d["sales"], np.nan)
r_sd = d.groupby(["sub_category", "dbin"])["ratio"].median()
r_sub = d.groupby("sub_category")["ratio"].median()
r_all = d["ratio"].median()


def ratio_for(row):
    k = (row["sub_category"], row["dbin"])
    v = r_sd.get(k, np.nan)
    if pd.isna(v):
        v = r_sub.get(row["sub_category"], r_all)
    return v


d["ratio_f"] = d.apply(ratio_for, axis=1)
d["profit_f"] = d["profit"].fillna(d["ratio_f"] * d["sales_f"])
d["profit_f"] = d["profit_f"].fillna(d["profit"].median())

# quick sanity check: mask known profits and compare against median fill
chk = d[d["profit"].notna()].sample(frac=0.1, random_state=0)
mae_model = (chk["ratio_f"] * chk["sales_f"] - chk["profit"]).abs().mean()
mae_med = (d["profit"].median() - chk["profit"]).abs().mean()
print(f"Profit repair MAE (in-sample): {mae_model:.2f} vs median fill {mae_med:.2f}")

rep = d.drop_duplicates("order_id").set_index("order_id")

# ---------------------------------------------------------------- Part C: trend
# monthly totals using repaired sales (so missing sales do not bias totals down)
m = d.groupby("ym")["sales_f"].sum()
t = np.arange(len(m))
mon = np.array([p.month for p in m.index])
X = np.column_stack([np.ones(len(m)), t] + [(mon == k).astype(float) for k in range(2, 13)])
beta, *_ = np.linalg.lstsq(X, np.log(m.values), rcond=None)
res = np.log(m.values) - X @ beta
smear = np.exp(res.var() / 2)
future = {}
for i, mm in enumerate(range(1, 7)):
    tt = len(m) + i
    x = np.array([1, tt] + [1.0 if mm == k else 0.0 for k in range(2, 13)])
    future[f"T_2023-{mm:02d}"] = float(np.exp(x @ beta) * smear)

# ---------------------------------------------------------------- write submission
vals = []
for _id in sample["id"]:
    if _id.startswith("Q"):
        v = ans[_id]
    elif _id.startswith("R_"):
        oid, col = _id[2:].rsplit("_", 1)
        v = rep.at[oid, "sales_f"] if col == "sales" else rep.at[oid, "profit_f"]
    else:
        v = future[_id]
    if isinstance(v, (float, np.floating)):
        v = round(float(v), 6)
    vals.append(v)
out = pd.DataFrame({"id": sample["id"], "value": vals})
out.to_csv("submission.csv", index=False)
print(out.head(45).to_string())
print("Wrote submission.csv with", len(out), "rows (expected 1246)")
