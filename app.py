from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import streamlit as st

BASE_DIR = Path(__file__).parent
BETA = 0.015

# Ranges covered by the training pairs (Data/CleanedData/brac_pairs.csv)
TRAINED_RANGES = {
    "later_brac": (0.007, 0.099),
    "hours_between": (0.08, 1.5),
    "age": (23, 55),
    "bmi": (29.8, 51.0),
}


@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "Models" / "pairs_model.pkl")


@st.cache_data
def load_results():
    summary = pd.read_csv(BASE_DIR / "Results" / "pairs_summary.csv")
    predictions = pd.read_csv(BASE_DIR / "Results" / "pairs_predictions.csv")
    return summary, predictions


def predict(model, inputs):
    X = pd.DataFrame([inputs])
    widmark = inputs["widmark_estimate"]

    # Each tree gives its own correction; their spread is the range
    preprocessing = model.named_steps["preprocessing"]
    forest = model.named_steps["model"]
    X_t = preprocessing.transform(X)
    tree_corrections = np.array([tree.predict(X_t)[0] for tree in forest.estimators_])

    estimate = max(widmark + tree_corrections.mean(), 0.0)
    low, high = np.percentile(widmark + tree_corrections, [10, 90])

    return estimate, max(low, 0.0), max(high, 0.0)


def feature_importance(model):
    preprocessing = model.named_steps["preprocessing"]
    forest = model.named_steps["model"]

    names = [
        name.split("__", 1)[1]
        for name in preprocessing.get_feature_names_out()
    ]

    importance = pd.Series(forest.feature_importances_, index=names)

    # Fold one-hot columns back into their original input
    importance = importance.groupby(
        lambda name: "sex" if name.startswith("sex_") else "group" if name.startswith("group_") else name
    ).sum()

    return importance.sort_values(ascending=False)


def out_of_range(inputs):
    return [
        f"{name.replace('_', ' ')} = {inputs[name]:g} (trained on {low:g}–{high:g})"
        for name, (low, high) in TRAINED_RANGES.items()
        if not low <= inputs[name] <= high
    ]


def estimate_tab(model):
    st.subheader("Estimate an earlier reading")

    left, right = st.columns(2)

    with left:
        later_brac = st.number_input("Later reading (g/dL)", 0.0, 0.5, 0.060, step=0.005, format="%.3f")
        hours = st.number_input("Hours between event and test", 0.0, 12.0, 1.0, step=0.25)
        sex = st.selectbox("Sex", ["m", "f"], format_func={"m": "Male", "f": "Female"}.get)
        group = st.selectbox("Study group", ["control", "glp1"], format_func={"control": "Control", "glp1": "GLP-1 medication"}.get)

    with right:
        age = st.number_input("Age", 18, 100, 35)
        height_cm = st.number_input("Height (cm)", 120.0, 230.0, 170.0)
        weight_kg = st.number_input("Weight (kg)", 30.0, 250.0, 100.0)
        bmi = weight_kg / (height_cm / 100) ** 2
        st.metric("BMI", f"{bmi:.1f}")

    widmark = later_brac + BETA * hours

    inputs = {
        "later_brac": later_brac,
        "hours_between": hours,
        "widmark_estimate": widmark,
        "age": age,
        "weight_kg": weight_kg,
        "height_cm": height_cm,
        "bmi": bmi,
        "sex": sex,
        "group": group,
    }

    estimate, low, high = predict(model, inputs)

    st.divider()
    a, b = st.columns(2)
    a.metric("Widmark estimate", f"{widmark:.3f} g/dL", help=f"Later reading + {BETA} × hours")
    b.metric("ML estimate", f"{estimate:.3f} g/dL", delta=f"{estimate - widmark:+.3f} vs Widmark", delta_color="off")
    b.caption(f"Range across trees (10th–90th percentile): {low:.3f} – {high:.3f} g/dL")

    warnings = out_of_range(inputs)
    if warnings:
        st.warning("Outside the training data, so treat the ML estimate with caution:\n\n- " + "\n- ".join(warnings))

    st.info(
        "Trained on one 90-minute breath-alcohol study (20 people, 720 pairs). "
        "The ML model is most reliable while alcohol is still rising (pre-peak); "
        "after the peak, Widmark has been more accurate.\n\n"
        "Widmark always assumes alcohol was being eliminated, so it estimates higher for earlier times. "
        "In this study most earlier readings were taken while people were still drinking, "
        "so the model has learned that the earlier reading is often lower."
    )


def evaluation_tab(model):
    summary, predictions = load_results()

    st.subheader("Widmark vs ML, leave-one-person-out")
    st.caption("Each ML prediction comes from a model that never saw that person. Lower is better.")

    table = summary.rename(columns={
        "pairs": "Pairs",
        "count": "Count",
        "widmark_mae": "Widmark MAE",
        "ml_mae": "ML MAE",
        "improvement_pct": "Improvement %",
    })
    st.dataframe(
        table.style.format({"Widmark MAE": "{:.4f}", "ML MAE": "{:.4f}", "Improvement %": "{:+.1f}%"}),
        hide_index=True,
        width="stretch",
    )

    st.bar_chart(
        summary.set_index("pairs")[["widmark_mae", "ml_mae"]].rename(columns={"widmark_mae": "Widmark", "ml_mae": "ML"}),
        stack=False,
        y_label="Mean absolute error (g/dL)",
    )

    st.subheader("Estimate vs actual")
    chart = predictions.melt(
        id_vars=["earlier_brac"],
        value_vars=["widmark_estimate", "ml_estimate"],
        var_name="method",
        value_name="estimate",
    )
    chart["method"] = chart["method"].map({"widmark_estimate": "Widmark", "ml_estimate": "ML"})
    st.scatter_chart(chart, x="earlier_brac", y="estimate", color="method", x_label="Actual earlier reading (g/dL)", y_label="Estimate (g/dL)")
    st.caption("Points on the diagonal are perfect estimates.")

    st.subheader("Which inputs the model relies on")
    st.bar_chart(feature_importance(model), horizontal=True, x_label="Importance")


def main():
    st.set_page_config(page_title="BAC Back-Calculation", layout="wide")
    st.title("AI-Augmented Forensic Alcohol Interpretation")
    st.caption("Prototype: estimating an earlier blood alcohol reading from a later test")

    model = load_model()

    estimate, evaluation = st.tabs(["Estimate", "Evaluation"])
    with estimate:
        estimate_tab(model)
    with evaluation:
        evaluation_tab(model)


if __name__ == "__main__":
    main()
