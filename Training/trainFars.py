from pathlib import Path
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def load_data():
    base_dir = Path(__file__).parent.parent

    file_path = (
        base_dir
        / "Data"
        / "CleanedData"
        / "combined_FARS_2022_2024.csv"
    )

    df = pd.read_csv(
        file_path,
        low_memory=False
    )

    return df


def prepare_data(df):

    features = [
        "age",
        "sex",
        "person_type",
        "test_type",
        "drug_status",
        "injury_severity",
        "elapsed_time_min",
        "crash_hour",
        "crash_minute"
    ]

    target = "bac"

    # Keep rows that have a BAC target
    df = df.dropna(
        subset=[target]
    )

    # Training data
    train_df = df[
        df["source_year"].isin(
            [2022, 2023]
        )
    ].copy()

    # Testing data
    test_df = df[
        df["source_year"] == 2024
    ].copy()

    X_train = train_df[features]
    y_train = train_df[target]

    X_test = test_df[features]
    y_test = test_df[target]

    return (
        X_train,
        X_test,
        y_train,
        y_test
    )


def build_model():

    numeric_features = [
        "age",
        "elapsed_time_min",
        "crash_hour",
        "crash_minute"
    ]

    categorical_features = [
        "sex",
        "person_type",
        "test_type",
        "drug_status",
        "injury_severity"
    ]

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categories",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categorical_features
            ),
            (
                "numbers",
                "passthrough",
                numeric_features
            )
        ]
    )

    model = RandomForestRegressor(
        n_estimators=150,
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


def evaluate_model(
    model,
    X_test,
    y_test
):

    predictions = model.predict(
        X_test
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = mse ** 0.5

    r2 = r2_score(
        y_test,
        predictions
    )

    print()
    print("FARS MODEL RESULTS")
    print("--------------------------")

    print("MAE:", mae)
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("R²:", r2)

    results = pd.DataFrame({
        "actual_bac":
            y_test.values,

        "predicted_bac":
            predictions
    })

    results["absolute_error"] = (
        results["actual_bac"]
        - results["predicted_bac"]
    ).abs()

    print()
    print("Sample predictions:")
    print(
        results.head(20)
    )

    return results


def save_results(results):

    base_dir = (
        Path(__file__)
        .parent
        .parent
    )

    results_folder = (
        base_dir
        / "Results"
    )

    results_folder.mkdir(
        exist_ok=True
    )

    results.to_csv(
        results_folder
        / "fars_predictions.csv",
        index=False
    )


def save_model(model):

    base_dir = (
        Path(__file__)
        .parent
        .parent
    )

    model_folder = (
        base_dir
        / "Models"
    )

    model_folder.mkdir(
        exist_ok=True
    )

    model_path = (
        model_folder
        / "fars_model.pkl"
    )

    joblib.dump(
        model,
        model_path
    )

    print()
    print(
        "Model saved to:",
        model_path
    )


def main():

    print(
        "Loading FARS data..."
    )

    df = load_data()

    print(
        "Total rows:",
        len(df)
    )

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = prepare_data(df)

    print(
        "Training rows:",
        len(X_train)
    )

    print(
        "Testing rows:",
        len(X_test)
    )

    print()
    print(
        "Training model..."
    )

    model = build_model()

    model.fit(
        X_train,
        y_train
    )

    print(
        "Training complete."
    )

    results = evaluate_model(
        model,
        X_test,
        y_test
    )

    save_results(results)

    save_model(model)


if __name__ == "__main__":
    main()