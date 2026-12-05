from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

BETA = 0.015

NUMERIC_FEATURES = [
    "later_brac",
    "hours_between",
    "widmark_estimate",
    "age",
    "weight_kg",
    "height_cm",
    "bmi"
]

CATEGORICAL_FEATURES = [
    "sex",
    "group"
]


def load_data():
    base_dir = Path(__file__).parent.parent

    file_path = (
        base_dir
        / "Data"
        / "CleanedData"
        / "brac_pairs.csv"
    )

    df = pd.read_csv(file_path)

    # Same formula as Data/widmark_baseline.py
    df["widmark_estimate"] = df["later_brac"] + BETA * df["hours_between"]

    # The model learns how far off Widmark is, not the BAC itself
    df["widmark_error"] = df["earlier_brac"] - df["widmark_estimate"]

    return df


def build_model():

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categories",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                CATEGORICAL_FEATURES
            ),
            (
                "numbers",
                "passthrough",
                NUMERIC_FEATURES
            )
        ]
    )

    model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline(
        steps=[
            (
                "preprocessing",
                preprocessing
            ),
            (
                "model",
                model
            )
        ]
    )

    return pipeline


def leave_one_person_out(df):

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["widmark_error"]

    # Every prediction comes from a model that never saw that person
    predicted_error = cross_val_predict(
        build_model(),
        X,
        y,
        groups=df["subject_id"],
        cv=LeaveOneGroupOut(),
        n_jobs=-1
    )

    results = df[["subject_id", "phase", "later_brac", "hours_between", "earlier_brac", "widmark_estimate"]].copy()
    results["ml_estimate"] = (results["widmark_estimate"] + predicted_error).clip(lower=0)
    results["widmark_abs_error"] = (results["widmark_estimate"] - results["earlier_brac"]).abs()
    results["ml_abs_error"] = (results["ml_estimate"] - results["earlier_brac"]).abs()

    return results


def summarize(results):

    rows = [("all", results)] + list(results.groupby("phase"))

    summary = pd.DataFrame([
        {
            "pairs": name,
            "count": len(group),
            "widmark_mae": group["widmark_abs_error"].mean(),
            "ml_mae": group["ml_abs_error"].mean()
        }
        for name, group in rows
    ])

    summary["improvement_pct"] = (
        (summary["widmark_mae"] - summary["ml_mae"])
        / summary["widmark_mae"]
        * 100
    )

    print()
    print("WIDMARK VS ML (leave-one-person-out)")
    print("------------------------------------")
    print(summary.round(4).to_string(index=False))

    return summary


def save_outputs(df, results, summary):

    base_dir = Path(__file__).parent.parent

    results_folder = base_dir / "Results"
    results_folder.mkdir(exist_ok=True)

    results.to_csv(results_folder / "pairs_predictions.csv", index=False)
    summary.to_csv(results_folder / "pairs_summary.csv", index=False)

    # Final model for the app is trained on every person
    model = build_model()
    model.fit(
        df[NUMERIC_FEATURES + CATEGORICAL_FEATURES],
        df["widmark_error"]
    )

    model_folder = base_dir / "Models"
    model_folder.mkdir(exist_ok=True)

    model_path = model_folder / "pairs_model.pkl"
    joblib.dump(model, model_path)

    print()
    print("Results saved to:", results_folder)
    print("Model saved to:", model_path)


def main():
    df = load_data()
    results = leave_one_person_out(df)
    summary = summarize(results)
    save_outputs(df, results, summary)


if __name__ == "__main__":
    main()
