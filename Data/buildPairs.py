from pathlib import Path
from itertools import combinations
import pandas as pd

PERSON_COLS = ["subject_id", "sex", "age", "weight_kg", "height_cm", "bmi", "group"]


def load_data():
    base_dir = Path(__file__).parent
    return pd.read_csv(base_dir / "CleanedData" / "cleaned_brac_subj_data.csv")


def build_pairs(df):
    rows = []

    for _, person in df.groupby("subject_id"):
        person = person.sort_values("elapsed_time_min")
        peak_time = person.loc[person["brac"].idxmax(), "elapsed_time_min"]

        for (_, earlier), (_, later) in combinations(person.iterrows(), 2):
            # Can't back-calculate from a reading with no alcohol in it
            if later["brac"] <= 0:
                continue

            row = {col: earlier[col] for col in PERSON_COLS}
            row["later_brac"] = later["brac"]
            row["hours_between"] = (later["elapsed_time_min"] - earlier["elapsed_time_min"]) / 60
            row["earlier_brac"] = earlier["brac"]
            row["phase"] = "pre_peak" if earlier["elapsed_time_min"] < peak_time else "post_peak"
            rows.append(row)

    return pd.DataFrame(rows)


if __name__ == "__main__":
    pairs = build_pairs(load_data())
    out = Path(__file__).parent / "CleanedData" / "brac_pairs.csv"
    pairs.to_csv(out, index=False)
    print(f"Saved {len(pairs)} pairs from {pairs['subject_id'].nunique()} people to {out}")
    print(pairs["phase"].value_counts())
