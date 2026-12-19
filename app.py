from __future__ import annotations

import html
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


APP_DIR = Path(__file__).resolve().parent
DATA_FILENAME = "student_placement_prediction_dataset_2026.csv"
TARGET_COLUMN = "placement_status"
MODEL_VERSION = "1"
EXCLUDED_COLUMNS = {"student_id", "salary_package_lpa"}
CLASS_LABELS = ["Not Placed", "Placed"]
SKILL_COLUMNS = [
    "coding_skill_score",
    "aptitude_score",
    "communication_skill_score",
    "logical_reasoning_score",
    "mock_interview_score",
]

st.set_page_config(
    page_title="Student Placement Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
        --navy: #07111f;
        --panel: #0e1b2d;
        --panel-light: #12243a;
        --cyan: #31d6e8;
        --blue: #5798ff;
        --muted: #9aacc2;
        --line: rgba(148, 181, 216, .15);
    }
    .stApp {
        background:
            radial-gradient(ellipse at 70% 0%, rgba(32, 90, 150, .19), transparent 42%),
            var(--navy);
        color: #eef5ff;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1a2b 0%, #091321 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] * { color: #e8f1fb; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1440px; }
    h1, h2, h3 { letter-spacing: -.025em; color: #f2f7ff; }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(18, 36, 58, .96), rgba(11, 25, 42, .96));
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 18px 20px;
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: #f3f8ff; }
    .hero-kicker {
        color: var(--cyan); text-transform: uppercase; letter-spacing: .16em;
        font-size: .76rem; font-weight: 700; margin-bottom: .35rem;
    }
    .hero-subtitle { color: var(--muted); font-size: 1.03rem; }
    .section-note { color: var(--muted); font-size: .9rem; }
    .insight-card {
        background: linear-gradient(145deg, rgba(18, 36, 58, .95), rgba(10, 23, 39, .95));
        border: 1px solid var(--line); border-radius: 16px; padding: 18px 20px;
        min-height: 116px; margin-bottom: 12px;
    }
    .insight-card .label {
        color: var(--muted); font-size: .78rem; text-transform: uppercase;
        letter-spacing: .08em; margin-bottom: 8px;
    }
    .insight-card .value { color: #f2f7ff; font-size: 1.55rem; font-weight: 700; }
    .insight-card .detail { color: var(--muted); font-size: .84rem; margin-top: 5px; }
    div[data-testid="stForm"] {
        background: rgba(14, 27, 45, .72); border: 1px solid var(--line);
        border-radius: 16px; padding: 22px;
    }
    [data-testid="stAlert"] { border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


def find_dataset() -> Path | None:
    candidates = [
        APP_DIR / DATA_FILENAME,
        Path.home() / "Downloads" / DATA_FILENAME,
        Path.cwd() / DATA_FILENAME,
        Path.cwd() / "Downloads" / DATA_FILENAME,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


@st.cache_data(show_spinner=False)
def read_dataset(path: str, modified_ns: int, file_size: int) -> pd.DataFrame:
    del modified_ns, file_size
    data = pd.read_csv(path)
    if data.columns.duplicated().any():
        raise ValueError("The dataset contains duplicate column names.")
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Required target column '{TARGET_COLUMN}' was not found.")

    labels = data[TARGET_COLUMN].astype("string").str.strip().str.casefold()
    label_map = {"placed": "Placed", "not placed": "Not Placed"}
    unknown_labels = sorted(set(labels.dropna().unique()) - set(label_map))
    if labels.isna().any() or unknown_labels:
        raise ValueError(
            "The placement_status column must contain only 'Placed' and "
            f"'Not Placed' values; found unsupported values: {unknown_labels}."
        )
    data[TARGET_COLUMN] = labels.map(label_map).astype(str)

    features = [
        column
        for column in data.columns
        if column != TARGET_COLUMN and column not in EXCLUDED_COLUMNS
    ]
    if not features:
        raise ValueError("No eligible student features were found in the dataset.")
    empty_features = [column for column in features if data[column].isna().all()]
    if empty_features:
        raise ValueError(
            "These input features contain no usable values: "
            + ", ".join(empty_features)
        )
    if data[TARGET_COLUMN].nunique() != 2:
        raise ValueError("The dataset must contain both placement outcome classes.")
    if data[TARGET_COLUMN].value_counts().min() < 2:
        raise ValueError("Each placement outcome needs at least two records.")
    return data


def _feature_importance(pipeline: Pipeline, feature_columns: tuple[str, ...]) -> pd.DataFrame:
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    values = pipeline.named_steps["classifier"].feature_importances_
    grouped: dict[str, float] = {}
    ordered_columns = sorted(feature_columns, key=len, reverse=True)

    for name, value in zip(names, values):
        transformed_name = name.split("__", maxsplit=1)[-1]
        original_column = next(
            (
                column
                for column in ordered_columns
                if transformed_name == column
                or transformed_name.startswith(f"{column}_")
            ),
            transformed_name,
        )
        grouped[original_column] = grouped.get(original_column, 0.0) + float(value)

    return (
        pd.DataFrame(
            {"Feature": list(grouped.keys()), "Importance": list(grouped.values())}
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )


def _build_pipeline(
    numeric_features: tuple[str, ...], categorical_features: tuple[str, ...]
) -> Pipeline:
    transformers = []
    if numeric_features:
        numeric_pipeline = Pipeline(
            steps=[("imputer", SimpleImputer(strategy="median"))]
        )
        transformers.append(("numeric", numeric_pipeline, list(numeric_features)))
    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="constant", fill_value="Unknown"),
                ),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, list(categorical_features))
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )
    classifier = RandomForestClassifier(
        n_estimators=120,
        max_depth=16,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline(
        steps=[("preprocessor", preprocessor), ("classifier", classifier)]
    )


@st.cache_resource(show_spinner="Training and evaluating the placement model...")
def load_or_train_model(
    dataset_path: str,
    fingerprint: str,
    feature_columns: tuple[str, ...],
    numeric_features: tuple[str, ...],
    categorical_features: tuple[str, ...],
) -> dict:
    model_path = APP_DIR / "student_placement_model.joblib"
    if model_path.is_file():
        artifact = joblib.load(model_path)
        if (
            isinstance(artifact, dict)
            and artifact.get("fingerprint") == fingerprint
            and artifact.get("model_version") == MODEL_VERSION
            and artifact.get("feature_columns") == feature_columns
            and isinstance(artifact.get("pipeline"), Pipeline)
        ):
            return artifact

    data = pd.read_csv(dataset_path)
    labels = data[TARGET_COLUMN].astype("string").str.strip().str.casefold()
    y = labels.map({"placed": "Placed", "not placed": "Not Placed"}).astype(str)
    X = data.loc[:, list(feature_columns)]
    x_train, x_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    pipeline = _build_pipeline(numeric_features, categorical_features)
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, pos_label="Placed", zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, pos_label="Placed", zero_division=0)
        ),
        "f1": float(f1_score(y_test, predictions, pos_label="Placed", zero_division=0)),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=CLASS_LABELS
        ).tolist(),
        "test_size": int(len(y_test)),
        "train_size": int(len(y_train)),
        "baseline_accuracy": float(y_train.value_counts(normalize=True).max()),
    }
    if hasattr(pipeline, "predict_proba"):
        placed_index = list(pipeline.classes_).index("Placed")
        probabilities = pipeline.predict_proba(x_test)[:, placed_index]
        metrics["roc_auc"] = float(
            roc_auc_score((y_test == "Placed").astype(int), probabilities)
        )

    artifact = {
        "fingerprint": fingerprint,
        "model_version": MODEL_VERSION,
        "feature_columns": feature_columns,
        "pipeline": pipeline,
        "metrics": metrics,
        "feature_importance": _feature_importance(pipeline, feature_columns),
        "model_name": "Random Forest Classifier",
    }
    joblib.dump(artifact, model_path, compress=3)
    return artifact


def render_heading(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hero-kicker">{html.escape(kicker)}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(
        f'<div class="hero-subtitle">{html.escape(subtitle)}</div>',
        unsafe_allow_html=True,
    )


def _format_percent(value: float) -> str:
    return f"{value:.1%}"


def render_overview(data: pd.DataFrame, dataset_path: Path) -> None:
    render_heading(
        "Placement intelligence",
        "Student Placement Overview",
        "A clear view of student outcomes, academic readiness, and placement patterns.",
    )

    total = len(data)
    placed = int((data[TARGET_COLUMN] == "Placed").sum())
    not_placed = total - placed
    placement_rate = placed / total if total else 0
    cgpa_average = float(pd.to_numeric(data["cgpa"], errors="coerce").mean())

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total students", f"{total:,}")
    with col2:
        st.metric("Placed students", f"{placed:,}")
    with col3:
        st.metric("Not placed", f"{not_placed:,}")
    with col4:
        st.metric("Placement rate", _format_percent(placement_rate))

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Placement outcomes")
        outcomes = (
            data[TARGET_COLUMN]
            .value_counts()
            .rename_axis("Outcome")
            .reset_index(name="Students")
        )
        chart = px.pie(
            outcomes,
            names="Outcome",
            values="Students",
            hole=0.7,
            color="Outcome",
            color_discrete_map={"Placed": "#31d6e8", "Not Placed": "#416489"},
        )
        chart.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend_title_text="",
            margin=dict(t=20, b=20, l=10, r=10),
        )
        st.plotly_chart(chart, width="stretch")
    with right:
        st.subheader("Dataset snapshot")
        st.markdown(
            f"""
            <div class="insight-card">
              <div class="label">Source file</div>
              <div class="value" style="font-size:1.04rem">{html.escape(dataset_path.name)}</div>
              <div class="detail">Loaded from {html.escape(str(dataset_path.parent))}</div>
            </div>
            <div class="insight-card">
              <div class="label">Usable model inputs</div>
              <div class="value">{len([c for c in data.columns if c != TARGET_COLUMN and c not in EXCLUDED_COLUMNS])}</div>
              <div class="detail">Identifier and salary outcome excluded to avoid leakage</div>
            </div>
            <div class="insight-card">
              <div class="label">Average CGPA</div>
              <div class="value">{cgpa_average:.2f}</div>
              <div class="detail">Descriptive dataset average</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Outcome by academic performance")
    cgpa_chart = px.histogram(
        data,
        x="cgpa",
        color=TARGET_COLUMN,
        barmode="overlay",
        opacity=0.78,
        nbins=28,
        color_discrete_map={"Placed": "#31d6e8", "Not Placed": "#5798ff"},
        labels={"cgpa": "CGPA", TARGET_COLUMN: "Placement outcome"},
    )
    cgpa_chart.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=20, b=20),
    )
    st.plotly_chart(cgpa_chart, width="stretch")
    st.caption(
        "Placement status is the prediction target. Salary package and student ID "
        "are not used as model inputs."
    )


def render_prediction(data: pd.DataFrame, bundle: dict, feature_columns: tuple[str, ...]) -> None:
    render_heading(
        "Personalized estimate",
        "Student Placement Prediction",
        "Enter a student profile using the exact eligible features from the training dataset.",
    )
    st.info(
        "Predictions estimate patterns learned from historical data; they are not "
        "a guarantee of an individual outcome."
    )

    feature_columns_by_type = {
        "numeric": [
            column
            for column in feature_columns
            if pd.api.types.is_numeric_dtype(data[column])
        ],
        "categorical": [
            column
            for column in feature_columns
            if not pd.api.types.is_numeric_dtype(data[column])
        ],
    }
    values: dict[str, object] = {}
    with st.form("student_profile"):
        form_columns = st.columns(2)
        for index, feature in enumerate(feature_columns):
            container = form_columns[index % 2]
            with container:
                if feature in feature_columns_by_type["numeric"]:
                    series = pd.to_numeric(data[feature], errors="coerce").dropna()
                    lower = float(series.min())
                    upper = float(series.max())
                    default = float(series.median())
                    is_integer = pd.api.types.is_integer_dtype(data[feature])
                    if not np.isfinite([lower, upper, default]).all():
                        st.error(f"Cannot create a valid input range for {feature}.")
                        st.stop()
                    if is_integer:
                        values[feature] = st.number_input(
                            feature.replace("_", " ").title(),
                            min_value=int(np.floor(lower)),
                            max_value=int(np.ceil(upper)),
                            value=int(round(default)),
                            step=1,
                            key=f"input_{feature}",
                        )
                    else:
                        step = max((upper - lower) / 100, 0.01)
                        values[feature] = st.number_input(
                            feature.replace("_", " ").title(),
                            min_value=lower,
                            max_value=upper,
                            value=min(max(default, lower), upper),
                            step=step,
                            format="%.2f",
                            key=f"input_{feature}",
                        )
                else:
                    options = sorted(data[feature].dropna().astype(str).unique())
                    if not options:
                        options = ["Unknown"]
                    values[feature] = st.selectbox(
                        feature.replace("_", " ").title(),
                        options=options,
                        key=f"input_{feature}",
                    )

        submitted = st.form_submit_button(
            "Predict placement likelihood", type="primary", width="stretch"
        )

    if not submitted:
        st.caption(
            f"All {len(feature_columns)} inputs are derived from the dataset schema. "
            "Numeric fields are bounded by observed training values."
        )
        return

    student = pd.DataFrame(
        [[values[column] for column in feature_columns]],
        columns=list(feature_columns),
    )
    try:
        prediction = bundle["pipeline"].predict(student)[0]
        probabilities = bundle["pipeline"].predict_proba(student)[0]
        class_labels = list(bundle["pipeline"].classes_)
    except (ValueError, KeyError) as error:
        st.error(f"The student profile could not be evaluated: {error}")
        return

    probability_by_class = dict(zip(class_labels, probabilities))
    placed_probability = float(probability_by_class["Placed"])
    if prediction == "Placed":
        st.success(f"Prediction: likely to be placed · {placed_probability:.1%} estimated probability")
    else:
        st.warning(
            f"Prediction: not likely to be placed · {placed_probability:.1%} "
            "estimated probability of placement"
        )

    result_left, result_right = st.columns(2)
    with result_left:
        st.metric("Predicted outcome", str(prediction))
    with result_right:
        st.metric("Estimated placement probability", _format_percent(placed_probability))
    st.caption(
        "Probability is the classifier's estimate, not a calibrated guarantee. "
        "Model evaluation uses a stratified holdout split."
    )


def render_analytics(data: pd.DataFrame) -> None:
    render_heading(
        "Student analytics",
        "Explore Placement Patterns",
        "Compare academic indicators, skill scores, internships, and project experience.",
    )

    first, second = st.columns(2)
    with first:
        st.subheader("CGPA distribution")
        chart = px.histogram(
            data,
            x="cgpa",
            color=TARGET_COLUMN,
            marginal="box",
            nbins=30,
            barmode="overlay",
            opacity=0.75,
            color_discrete_map={"Placed": "#31d6e8", "Not Placed": "#5798ff"},
            labels={TARGET_COLUMN: "Placement outcome"},
        )
        chart.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(chart, width="stretch")

    skill_columns = [column for column in SKILL_COLUMNS if column in data.columns]
    with second:
        st.subheader("Skill profile by outcome")
        skill_means = data.groupby(TARGET_COLUMN)[skill_columns].mean().T
        skill_means.index = [column.replace("_", " ").title() for column in skill_means.index]
        skill_means.index.name = "Skill"
        chart = px.bar(
            skill_means.reset_index().melt(id_vars="Skill", var_name="Outcome", value_name="Average score"),
            x="Skill",
            y="Average score",
            color="Outcome",
            barmode="group",
            color_discrete_map={"Placed": "#31d6e8", "Not Placed": "#5798ff"},
        )
        chart.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_tickangle=-25,
        )
        st.plotly_chart(chart, width="stretch")

    first, second = st.columns(2)
    with first:
        st.subheader("Internship experience")
        chart = px.histogram(
            data,
            x="internships_count",
            color=TARGET_COLUMN,
            barmode="group",
            color_discrete_map={"Placed": "#31d6e8", "Not Placed": "#5798ff"},
            labels={"internships_count": "Number of internships"},
        )
        chart.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(chart, width="stretch")
    with second:
        st.subheader("Project experience")
        chart = px.histogram(
            data,
            x="projects_count",
            color=TARGET_COLUMN,
            barmode="group",
            color_discrete_map={"Placed": "#31d6e8", "Not Placed": "#5798ff"},
            labels={"projects_count": "Number of projects"},
        )
        chart.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(chart, width="stretch")

    st.subheader("CGPA and coding skill relationship")
    chart = px.scatter(
        data.sample(min(5000, len(data)), random_state=42),
        x="cgpa",
        y="coding_skill_score",
        color=TARGET_COLUMN,
        opacity=0.62,
        color_discrete_map={"Placed": "#31d6e8", "Not Placed": "#5798ff"},
        labels={
            "cgpa": "CGPA",
            "coding_skill_score": "Coding skill score",
            TARGET_COLUMN: "Placement outcome",
        },
    )
    chart.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(chart, width="stretch")


def render_model_performance(bundle: dict) -> None:
    render_heading(
        "Model evaluation",
        "Model Performance",
        "Metrics are calculated on a stratified holdout set and are not training-set scores.",
    )
    metrics = bundle["metrics"]
    st.caption(
        f"{bundle['model_name']} · {metrics['train_size']:,} training records · "
        f"{metrics['test_size']:,} held-out records"
    )
    accuracy_gap = (metrics["accuracy"] - metrics["baseline_accuracy"]) * 100
    direction = "above" if accuracy_gap >= 0 else "below"
    st.warning(
        f"Holdout accuracy is {abs(accuracy_gap):.1f} percentage points {direction} "
        "a majority-class baseline. Treat predictions as exploratory and validate "
        "the model further before operational use."
    )

    metric_names = [
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1-score", "f1"),
        ("ROC-AUC", "roc_auc"),
    ]
    available_metrics = [(label, key) for label, key in metric_names if key in metrics]
    metric_columns = st.columns(len(available_metrics))
    for container, (label, key) in zip(metric_columns, available_metrics):
        with container:
            st.metric(label, _format_percent(metrics[key]))

    matrix = np.asarray(metrics["confusion_matrix"])
    heatmap = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=CLASS_LABELS,
            y=CLASS_LABELS,
            text=matrix,
            texttemplate="%{text}",
            colorscale=[[0, "#10233a"], [1, "#31d6e8"]],
            showscale=False,
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Students: %{z}<extra></extra>",
        )
    )
    heatmap.update_layout(
        title="Confusion matrix",
        xaxis_title="Predicted outcome",
        yaxis_title="Actual outcome",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=55, b=25),
    )
    st.plotly_chart(heatmap, width="stretch")
    st.caption(
        "This model is trained locally from the selected student dataset. "
        "The existing saved models in the project are used-car regression models "
        "and are not compatible with this classification task."
    )


def render_insights(data: pd.DataFrame, bundle: dict) -> None:
    render_heading(
        "What the data suggests",
        "Placement Insights",
        "Use model importance and descriptive comparisons to guide student support.",
    )
    st.caption(
        "These are associations in the supplied dataset, not causal effects or "
        "guarantees of an individual outcome."
    )

    importance = bundle["feature_importance"].head(12)
    st.subheader("Most influential model features")
    chart = px.bar(
        importance.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale=["#24507d", "#31d6e8"],
        labels={"Feature": "Student feature", "Importance": "Model importance"},
    )
    chart.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        coloraxis_showscale=False,
    )
    st.plotly_chart(chart, width="stretch")

    skill_columns = [column for column in SKILL_COLUMNS if column in data.columns]
    means = data.groupby(TARGET_COLUMN)[skill_columns].mean().T
    means.index = [column.replace("_", " ").title() for column in means.index]
    means.index.name = "Skill"
    chart = px.bar(
        means.reset_index().melt(id_vars="Skill", var_name="Outcome", value_name="Average score"),
        x="Skill",
        y="Average score",
        color="Outcome",
        barmode="group",
        color_discrete_map={"Placed": "#31d6e8", "Not Placed": "#5798ff"},
        title="Observed student skill trends",
    )
    chart.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_tickangle=-25,
    )
    st.plotly_chart(chart, width="stretch")

    comparison_columns = [
        column
        for column in [
            "cgpa",
            "internships_count",
            "projects_count",
            "coding_skill_score",
            "aptitude_score",
            "mock_interview_score",
        ]
        if column in data.columns
    ]
    comparison = data.groupby(TARGET_COLUMN)[comparison_columns].mean().T
    comparison.columns = [f"Average — {column}" for column in comparison.columns]
    comparison.index.name = "Feature"
    st.subheader("Descriptive comparisons")
    st.dataframe(comparison.round(2), width="stretch")


def main() -> None:
    dataset_path = find_dataset()
    if dataset_path is None:
        st.error(
            f"Could not find '{DATA_FILENAME}'. Place it beside app.py or in "
            "your Downloads folder, then restart the app."
        )
        st.stop()

    try:
        stat = dataset_path.stat()
        data = read_dataset(
            str(dataset_path),
            stat.st_mtime_ns,
            stat.st_size,
        )
    except (OSError, pd.errors.ParserError, ValueError) as error:
        st.error(f"Unable to load the student placement dataset: {error}")
        st.stop()

    feature_columns = tuple(
        column
        for column in data.columns
        if column != TARGET_COLUMN and column not in EXCLUDED_COLUMNS
    )
    numeric_features = tuple(
        column
        for column in feature_columns
        if pd.api.types.is_numeric_dtype(data[column])
    )
    categorical_features = tuple(
        column for column in feature_columns if column not in numeric_features
    )
    fingerprint = (
        f"{MODEL_VERSION}|{dataset_path}|{stat.st_size}|{stat.st_mtime_ns}"
    )

    try:
        bundle = load_or_train_model(
            str(dataset_path),
            fingerprint,
            feature_columns,
            numeric_features,
            categorical_features,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        st.error(f"Unable to load or train the placement model: {error}")
        st.stop()

    with st.sidebar:
        st.markdown("## 🎓 Placement AI")
        st.caption("STUDENT SUCCESS INTELLIGENCE")
        page = st.radio(
            "Navigate",
            [
                "Overview",
                "Student Placement Prediction",
                "Student Analytics",
                "Model Performance",
                "Insights",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        st.caption(f"Dataset · {len(data):,} students")
        st.caption(f"Model · {bundle['model_name']}")

    if page == "Overview":
        render_overview(data, dataset_path)
    elif page == "Student Placement Prediction":
        render_prediction(data, bundle, feature_columns)
    elif page == "Student Analytics":
        render_analytics(data)
    elif page == "Model Performance":
        render_model_performance(bundle)
    else:
        render_insights(data, bundle)


if __name__ == "__main__":
    main()
