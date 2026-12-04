from pathlib import Path
import pandas as pd


def main():
    base_dir = Path(__file__).parent
    cleaned_folder = base_dir / "CleanedData"

    fars_2022 = pd.read_csv(
        cleaned_folder /
        "cleaned_FARS2022NATIONALCSVPERSON.csv"
    )

    fars_2023 = pd.read_csv(
        cleaned_folder /
        "cleaned_FARS2023NATIONALCSVPERSON.csv"
    )

    fars_2024 = pd.read_csv(
        cleaned_folder /
        "cleaned_FARS2024NATIONALCSVPERSON.csv"
    )

    combined_fars = pd.concat(
        [
            fars_2022,
            fars_2023,
            fars_2024
        ],
        ignore_index=True
    )

    combined_fars = (
        combined_fars.drop_duplicates()
    )

    output_path = (
        cleaned_folder /
        "combined_FARS_2022_2024.csv"
    )

    combined_fars.to_csv(
        output_path,
        index=False
    )

    print(
        "Combined FARS dataset created"
    )

    print(
        "Total rows:",
        len(combined_fars)
    )


if __name__ == "__main__":
    main()