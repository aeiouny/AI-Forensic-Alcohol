from pathlib import Path
import pandas as pd


def load_data(filename):
    base_dir = Path(__file__).parent
    file_path = base_dir / "RawData" / filename

    return pd.read_csv(file_path, low_memory=False)


def select_columns(df):
    columns_needed = [
        "ST_CASE",
        "PER_NO",
        "AGE",
        "SEXNAME",
        "PER_TYPNAME",
        "DRINKINGNAME",
        "ALC_STATUSNAME",
        "ATST_TYPNAME",
        "ALC_RES",
        "ALC_RESNAME",
        "DRUGSNAME",
        "INJ_SEVNAME",
        "LAG_HRS",
        "LAG_MINS",
        "HOUR",
        "MINUTE"
    ]

    return df[columns_needed].copy()


def clean_numbers(df):
    numeric_columns = [
        "AGE",
        "ALC_RES",
        "LAG_HRS",
        "LAG_MINS",
        "HOUR",
        "MINUTE"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    return df


def clean_text(df):
    text_columns = [
        "SEXNAME",
        "PER_TYPNAME",
        "DRINKINGNAME",
        "ALC_STATUSNAME",
        "ATST_TYPNAME",
        "ALC_RESNAME",
        "DRUGSNAME",
        "INJ_SEVNAME"
    ]

    for column in text_columns:
        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
            .str.lower()
        )

    return df


def remove_missing_data(df):
    required_columns = [
        "AGE",
        "SEXNAME",
        "ALC_RES"
    ]

    return df.dropna(subset=required_columns)


def remove_invalid_data(df):
    # Remove impossible ages
    df = df[
        (df["AGE"] >= 0) &
        (df["AGE"] <= 120)
    ]

    # FARS special BAC codes
    invalid_bac_values = [
        995,
        996,
        997,
        998,
        999
    ]

    df = df[
        ~df["ALC_RES"].isin(invalid_bac_values)
    ]

    return df


def standardize_data(df, year):
    # Convert FARS BAC code to actual decimal BAC
    # Example: 217 -> 0.217
    df["bac"] = df["ALC_RES"] / 1000

    # Convert lag into one time measurement
    df["elapsed_time_min"] = (
        df["LAG_HRS"] * 60 +
        df["LAG_MINS"]
    )

    df = df.rename(columns={
        "AGE": "age",
        "SEXNAME": "sex",
        "PER_TYPNAME": "person_type",
        "DRINKINGNAME": "drinking_status",
        "ALC_STATUSNAME": "alcohol_test_status",
        "ATST_TYPNAME": "test_type",
        "DRUGSNAME": "drug_status",
        "INJ_SEVNAME": "injury_severity",
        "HOUR": "crash_hour",
        "MINUTE": "crash_minute"
    })

    df["source_dataset"] = "FARS"
    df["source_year"] = year

    return df


def remove_duplicates(df):
    return df.drop_duplicates()


def save_data(df, input_filename):
    base_dir = Path(__file__).parent

    output_folder = base_dir / "CleanedData"
    output_folder.mkdir(parents=True, exist_ok=True)

    input_path = Path(input_filename)
    output_filename = "cleaned_" + input_path.name

    output_path = output_folder / output_filename

    df.to_csv(output_path, index=False)

    print("Saved file to:")
    print(output_path.resolve())
    print("File exists:", output_path.exists())


def clean_fars(filename, year):
    df = load_data(filename)

    df = select_columns(df)
    df = clean_numbers(df)
    df = clean_text(df)
    df = remove_missing_data(df)
    df = remove_invalid_data(df)
    df = standardize_data(df, year)
    df = remove_duplicates(df)

    save_data(df, filename)

    print(
        f"Cleaned FARS {year}: "
        f"{len(df)} rows"
    )


def main():
    clean_fars(
        "FARS2022NATIONALCSVPERSON.csv",
        2022
    )

    clean_fars(
        "FARS2023NATIONALCSVPERSON.csv",
        2023
    )

    clean_fars(
        "FARS2024NATIONALCSVPERSON.csv",
        2024
    )


if __name__ == "__main__":
    main()