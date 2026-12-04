from pathlib import Path
import pandas as pd


def load_data(filename):
    base_dir = Path(__file__).parent

    return pd.read_csv(
        base_dir / "RawData" / filename
    )


def clean_detailed(df):
    df = df[
        [
            "casename",
            "features__Gender",
            "features__FrameSize",
            "features__AmountConsumed",
            "features__Meal",
            "features__Duration",
            "solution"
        ]
    ].copy()

    df = df.rename(columns={
        "casename":
            "case_id",

        "features__Gender":
            "sex",

        "features__FrameSize":
            "frame_size",

        "features__AmountConsumed":
            "alcohol_amount",

        "features__Meal":
            "meal_state",

        "features__Duration":
            "drinking_duration_min",

        "solution":
            "bac_category"
    })

    numeric_columns = [
        "frame_size",
        "alcohol_amount",
        "drinking_duration_min"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    text_columns = [
        "sex",
        "meal_state",
        "bac_category"
    ]

    for column in text_columns:
        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
            .str.lower()
        )

    df = df.dropna(
        subset=[
            "sex",
            "frame_size",
            "alcohol_amount",
            "drinking_duration_min",
            "bac_category"
        ]
    )

    df["source_dataset"] = (
        "BloodAlcoholDomain"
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
        "cleaned_detailed_data.csv",
        index=False
    )


def main():
    df = load_data(
        "detailed_data.csv"
    )

    df = clean_detailed(df)

    save_data(df)

    print(
        "Cleaned detailed dataset created"
    )


if __name__ == "__main__":
    main()