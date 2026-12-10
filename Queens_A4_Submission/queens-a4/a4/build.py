"""Build the labelled Queens table and verify the assignment counts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import FEATURES, build_features, zip_code

KEYS = ["borough", "block", "lot"]
PLUTO_FIELDS = set(KEYS + ["zipcode", "address", "bldgclass", "lotarea",
                          "bldgarea", "unitsres", "yearbuilt", "version"])


def load_sales(path, year):
    raw = pd.read_excel(path, header=6).dropna(how="all").drop_duplicates()
    sales = raw.rename(columns={"BOROUGH": "borough", "BLOCK": "block", "LOT": "lot",
                               "SALE PRICE": "price", "SALE DATE": "date"}).copy()
    category = sales["BUILDING CLASS CATEGORY"].astype("string").str.strip().str[:2]
    sales["price"] = pd.to_numeric(sales["price"].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")
    sales["date"] = pd.to_datetime(sales["date"], errors="coerce").dt.normalize()
    sales[KEYS] = sales[KEYS].apply(pd.to_numeric, errors="coerce")
    eligible = category.isin(["01", "02", "03"]) & sales["price"].ge(10_000)
    eligible &= sales["date"].dt.year.eq(year) & sales["borough"].eq(4)
    return sales.loc[eligible, KEYS + ["price", "date"]].dropna(subset=KEYS)


def load_pluto(path):
    pluto = pd.read_csv(path, usecols=lambda field: field.lower() in PLUTO_FIELDS,
                       low_memory=False, dtype={"bldgclass": "string"})
    pluto.columns = pluto.columns.str.lower()
    missing = PLUTO_FIELDS - set(pluto.columns)
    if missing:
        raise ValueError(f"Missing PLUTO columns: {sorted(missing)}")
    pluto = pluto.loc[pluto["borough"].eq("QN")].copy()
    if set(pluto["version"]) != {"24v2"}:
        raise ValueError("Expected PLUTO version 24v2")
    pluto["borough"] = 4
    return pluto


def label_sales(eligible):
    records = []
    for _, group in eligible.sort_values("date").groupby("zipcode"):
        dates = group["date"].to_numpy(dtype="datetime64[ns]")
        prices = group["price"].to_numpy()
        for sale in group.loc[group["date"].dt.year.eq(2025)].to_dict("records"):
            date = sale["date"]
            start = date - pd.DateOffset(months=12)
            lo, hi = np.searchsorted(dates, [start.to_datetime64(), date.to_datetime64()])
            if hi - lo < 20:
                continue
            median = float(np.median(prices[lo:hi]))
            records.append({**sale, **build_features(sale, date.date()),
                            "comparable_count": int(hi - lo), "zip_median": median,
                            "label": int(sale["price"] > median)})
    return pd.DataFrame.from_records(records).sort_values(["date", "block", "lot", "price"]).reset_index(drop=True)


def split_summary(rows):
    return {"rows": len(rows), "ones": int(rows["label"].sum()),
            "positive_share": float(rows["label"].mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sales-2024", type=Path, default=Path("data/2024_queens.xlsx"))
    parser.add_argument("--sales-2025", type=Path, default=Path("data/2025_queens.xlsx"))
    parser.add_argument("--pluto", type=Path, default=Path("data/pluto_24v2.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/labeled_2025.csv"))
    args = parser.parse_args()
    sales = pd.concat([load_sales(args.sales_2024, 2024), load_sales(args.sales_2025, 2025)])
    pluto = load_pluto(args.pluto)
    joined = sales.merge(pluto, on=KEYS, how="inner", validate="many_to_one")
    joined["zipcode"] = joined["zipcode"].map(zip_code)
    joined = joined.dropna(subset=["zipcode"]).astype(object).where(lambda frame: frame.notna(), None)
    joined["date"] = pd.to_datetime(joined["date"])
    labeled = label_sales(joined)
    development = labeled["date"].dt.month.le(6)
    counts = {
        "eligible_2025": int(joined["date"].dt.year.eq(2025).sum()),
        "labeled_2025": len(labeled),
        "development": split_summary(labeled.loc[development]),
        "holdout": split_summary(labeled.loc[~development]),
    }
    observed = (counts["eligible_2025"], len(labeled), counts["development"]["rows"],
                counts["development"]["ones"], counts["holdout"]["rows"], counts["holdout"]["ones"])
    expected = (7908, 7894, 3750, 2030, 4144, 2200)
    if observed != expected:
        raise ValueError(f"Reference checks failed. Expected {expected}, got {observed}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    labeled.to_csv(args.output, index=False)
    args.output.with_suffix(".checks.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts, indent=2))
    print("PASS: all reference counts and class shares match")


if __name__ == "__main__":
    main()
