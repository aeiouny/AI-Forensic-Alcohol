from pathlib import Path
import pandas as pd


def load_data(filename):
    base_dir = Path(__file__).parent

    return pd.read_csv(
        base_dir / "RawData" / filename
    )


def clean_gvs(df):
    columns_needed = [
        "Subject_ID",
        "Sex",
        "Age_years",
        "Weight_kg",
        "Height_cm",
        "BMI_kg/m²",
        "Alcohol_Condition",
        "Estimated_BAC_%"
    ]

    df = df[columns_needed].copy()

    # Keep only alcohol trials
    df = df[
        df["Alcohol_Condition"] ==
        "Alcohol"
    ]

    numeric_columns = [
        "Age_years",
        "Weight_kg",
        "Height_cm",
        "BMI_kg/m²",
        "Estimated_BAC_%"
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

    df = df.rename(columns={
        "Subject_ID": "subject_id",
        "Sex": "sex",
        "Age_years": "age",
        "Weight_kg": "weight_kg",
        "Height_cm": "height_cm",
        "BMI_kg/m²": "bmi",
        "Estimated_BAC_%":
            "estimated_bac"
    })

    df = df.dropna(
        subset=[
            "estimated_bac"
        ]
    )

    # Remove repeated stimulation-condition rows
    df = df.drop_duplicates(
        subset=[
            "subject_id",
            "estimated_bac"
        ]
    )

    df["source_dataset"] = "GVS"

    return df


def save_data(df):
    base_dir = Path(__file__).parent

    output_folder = (
        base_dir / "CleanedData"
    )

    output_folder.mkdir(exist_ok=True)

    df.to_csv(
        output_folder /
        "cleaned_GVS_Alcohol_Dataset.csv",
        index=False
    )


def main():
    df = load_data(
        "GVS_Alcohol_Dataset.csv"
    )

    df = clean_gvs(df)

    save_data(df)

    print(
        "Cleaned GVS dataset created"
    )

    print(
        "Rows:",
        len(df)
    )


if __name__ == "__main__":
    main()