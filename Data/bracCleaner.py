from pathlib import Path
import pandas as pd


def load_data(filename):
    base_dir = Path(__file__).parent

    return pd.read_csv(
        base_dir / "RawData" / filename
    )


def clean_brac(df):
    columns_needed = [
        "ID",
        "Sex",
        "Group",
        "Age",
        "Height",
        "Weight",
        "BMI",
        "Peak_Brac",
        "Min_0",
        "Min_10",
        "Min_15",
        "Min_20",
        "Min_35",
        "Min_40",
        "Min_55",
        "Min_60",
        "Min_90"
    ]

    df = df[columns_needed].copy()

    numeric_columns = [
        "Age",
        "Height",
        "Weight",
        "BMI",
        "Peak_Brac"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df["Sex"] = (
        df["Sex"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    df["Group"] = (
        df["Group"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    # Some rows have height and weight entered in each other's column
    # (inches can't exceed pounds for an adult); BMI confirms the swap
    swapped = df["Height"] > df["Weight"]
    df.loc[swapped, ["Height", "Weight"]] = (
        df.loc[swapped, ["Weight", "Height"]].values
    )

    # Convert inches to centimeters
    df["height_cm"] = (
        df["Height"] * 2.54
    )

    # Convert pounds to kilograms
    df["weight_kg"] = (
        df["Weight"] * 0.453592
    )

    df = df.rename(columns={
        "ID": "subject_id",
        "Sex": "sex",
        "Group": "group",
        "Age": "age",
        "BMI": "bmi",
        "Peak_Brac": "peak_brac"
    })

    time_columns = [
        "Min_0",
        "Min_10",
        "Min_15",
        "Min_20",
        "Min_35",
        "Min_40",
        "Min_55",
        "Min_60",
        "Min_90"
    ]

    # Change wide time columns into rows
    df = df.melt(
        id_vars=[
            "subject_id",
            "sex",
            "group",
            "age",
            "height_cm",
            "weight_kg",
            "bmi",
            "peak_brac"
        ],
        value_vars=time_columns,
        var_name="time_point",
        value_name="brac"
    )

    df["elapsed_time_min"] = (
        df["time_point"]
        .str.replace("Min_", "", regex=False)
    )

    df["elapsed_time_min"] = (
        pd.to_numeric(
            df["elapsed_time_min"],
            errors="coerce"
        )
    )

    df["brac"] = pd.to_numeric(
        df["brac"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["brac"]
    )

    df["source_dataset"] = (
        "VirginiaTech_BRAC"
    )

    df = df.drop_duplicates()

    return df


def save_data(df):
    base_dir = Path(__file__).parent

    output_folder = (
        base_dir / "CleanedData"
    )

    output_folder.mkdir(exist_ok=True)

    df.to_csv(
        output_folder /
        "cleaned_brac_subj_data.csv",
        index=False
    )


def main():
    df = load_data(
        "brac_subj_data.csv"
    )

    df = clean_brac(df)

    save_data(df)

    print(
        "Cleaned BrAC dataset created"
    )

    print(
        "Rows:",
        len(df)
    )


if __name__ == "__main__":
    main()