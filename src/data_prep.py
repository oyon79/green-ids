"""Step 1: clean the raw ToN-IoT CSV and save data/processed/clean.csv.

Run:  python -m src.data_prep
"""
import json
import pandas as pd
from src.config import RAW_CSV, PROCESSED, LEAKAGE_COLS, LABEL, TYPE


def load_and_clean():
    # utf-8-sig removes the BOM from the first column name
    df = pd.read_csv(RAW_CSV, encoding="utf-8-sig", low_memory=False)
    df.columns = df.columns.str.strip()
    info = {"raw_rows": len(df)}

    # 1. Drop exact duplicate rows BEFORE splitting (otherwise copies leak into test)
    df = df.drop_duplicates().reset_index(drop=True)
    info["rows_after_dedup"] = len(df)
    info["duplicates_dropped"] = info["raw_rows"] - len(df)

    # 2. Drop leakage columns (device identifiers, free text)
    df = df.drop(columns=LEAKAGE_COLS)

    # 3. Categorical columns: "-" (missing) is kept as its own category (project default),
    #    then every category is turned into an integer code (ordinal encoding).
    cat_cols = [c for c in df.columns if df[c].dtype == object and c != TYPE]
    mappings = {}
    for c in cat_cols:
        cats = sorted(df[c].astype(str).unique())
        mappings[c] = {v: i for i, v in enumerate(cats)}
        df[c] = df[c].astype(str).map(mappings[c]).astype("int32")
    info["categorical_cols"] = cat_cols
    return df, mappings, info


if __name__ == "__main__":
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df, mappings, info = load_and_clean()
    df.to_csv(PROCESSED / "clean.csv", index=False)
    (PROCESSED / "encoding_maps.json").write_text(json.dumps(mappings, indent=1))
    print(json.dumps(info, indent=1))
    print("clean shape:", df.shape)
