from pathlib import Path
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib


def load_data():
    base_dir = Path(__file__).parent.parent

    file_path = (
        base_dir
        / "Data"
        / "CleanedData"
        / "cleaned_brac_subj_data.csv"
    )

    return pd.read_csv(file_path)


def prepare_data(df):

    features = [
        "age",
        "sex",
        "height_cm",
        "weight_kg",
        "bmi",
        "elapsed_time_min",
        "group"
    ]

    target = "brac"

    df = df.dropna(
        subset=features + [target, "subject_id"]
    )

    X = df[features]
    y = df[target]

    groups = df["subject_id"]

    return X, y, groups


def split_data(X, y, groups):

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_index, test_index = next(
        splitter.split(
            X,
            y,
            groups=groups
        )
    )

    X_train = X.iloc[train_index]
    X_test = X.iloc[test_index]

    y_train = y.iloc[train_index]
    y_test = y.iloc[test_index]

    return (
        X_train,
        X_test,
        y_train,
        y_test
    )


def build_model():

    numeric_features = [
        "age",
        "height_cm",
        "weight_kg",
        "bmi",
        "elapsed_time_min"
    ]

    categorical_features = [
        "sex",
        "group"
    ]

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numbers",
                StandardScaler(),
                numeric_features
            ),
            (
                "categories",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categorical_features
            )
        ]
    )

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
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


def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    print()
    print("MODEL RESULTS")
    print("----------------")

    print("MAE:", mae)
    print("MSE:", mse)
    print("R²:", r2)

    results = pd.DataFrame({
        "actual_brac": y_test.values,
        "predicted_brac": predictions
    })

    print()
    print(results.head(10))


def save_model(model):

    base_dir = Path(__file__).parent.parent

    model_folder = (
        base_dir
        / "Models"
    )

    model_folder.mkdir(
        exist_ok=True
    )

    model_path = (
        model_folder
        / "brac_model.pkl"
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

    df = load_data()

    X, y, groups = prepare_data(df)

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = split_data(
        X,
        y,
        groups
    )

    model = build_model()

    model.fit(
        X_train,
        y_train
    )

    evaluate_model(
        model,
        X_test,
        y_test
    )

    save_model(model)


if __name__ == "__main__":
    main()