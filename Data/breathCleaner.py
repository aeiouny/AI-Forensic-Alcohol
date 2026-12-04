from pathlib import Path
import pandas as pd


def load_data(filename):
    base_dir = Path(__file__).parent

    return pd.read_csv(
        base_dir / "RawData" / filename,
        header=None
    )


def clean_breath(df):
    cleaned_rows = []

    current_drinker = None

    for i in range(len(df)):
        first_value = str(
            df.iloc[i, 0]
        ).strip()

        # Detect a new drinker block
        if first_value.startswith(
            "Drinker"
        ):
            current_drinker = first_value

        # Comparison rows use columns:
        # 7 = Draeger time
        # 8 = Draeger result
        # 9 = PAS time
        # 10 = PAS result

        if current_drinker is not None:
            draeger_time = df.iloc[i, 7]
            draeger_result = df.iloc[i, 8]

            pas_time = df.iloc[i, 9]
            pas_result = df.iloc[i, 10]

            draeger_numeric = pd.to_numeric(
                draeger_result,
                errors="coerce"
            )

            pas_numeric = pd.to_numeric(
                pas_result,
                errors="coerce"
            )

            if (
                pd.notna(draeger_numeric)
                or
                pd.notna(pas_numeric)
            ):
                cleaned_rows.append({
                    "subject_id":
                        current_drinker,

                    "draeger_time":
                        draeger_time,

                    "draeger_brac":
                        draeger_numeric,

                    "pas_time":
                        pas_time,

                    "pas_brac":
                        pas_numeric
                })

    cleaned_df = pd.DataFrame(
        cleaned_rows
    )

    cleaned_df["source_dataset"] = (
        "SCDABFS_Breath_Correlation"
    )

    cleaned_df = (
        cleaned_df.drop_duplicates()
    )

    return cleaned_df


def save_data(df):
    base_dir = Path(__file__).parent

    output_folder = (
        base_dir / "CleanedData"
    )

    output_folder.mkdir(exist_ok=True)

    df.to_csv(
        output_folder /
        "cleaned_Breath_Results.csv",
        index=False
    )


def main():
    df = load_data(
        "Breath Results 090525 SCDABFS Alcohol Correlation Study.xlsx - Breath Results.csv"
    )

    df = clean_breath(df)

    save_data(df)

    print(
        "Cleaned Breath Results created"
    )


if __name__ == "__main__":
    main()