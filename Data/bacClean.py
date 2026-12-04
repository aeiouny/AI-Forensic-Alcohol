from pathlib import Path
import pandas as pd


def load_data(filename):
    base_dir = Path(__file__).parent

    return pd.read_csv(
        base_dir / "RawData" / filename
    )


def clean_bac(df):
    df = df[
        [
            "student",
            "beers",
            "bac"
        ]
    ].copy()

    df["beers"] = pd.to_numeric(
        df["beers"],
        errors="coerce"
    )

    df["bac"] = pd.to_numeric(
        df["bac"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "beers",
            "bac"
        ]
    )

    df = df[
        (df["beers"] >= 0) &
        (df["bac"] >= 0)
    ]

    df = df.rename(columns={
        "student": "subject_id",
        "beers": "alcohol_amount"
    })

    df["alcohol_unit"] = "beers"

    df["source_dataset"] = (
        "OpenIntro_BAC"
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
        "cleaned_bac.csv",
        index=False
    )


def main():
    df = load_data("bac.csv")

    df = clean_bac(df)

    save_data(df)

    print(
        "Cleaned BAC dataset created"
    )


if __name__ == "__main__":
    main()