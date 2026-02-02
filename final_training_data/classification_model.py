from pathlib import Path
import os
import re
import subprocess
import sys

import pandas as pd
import numpy as np
import matplotlib
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict

try:
    from IPython import get_ipython  # type: ignore
    IN_IPYTHON = get_ipython() is not None
except Exception:
    IN_IPYTHON = False

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    mean_squared_error,
    precision_score,
    recall_score,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.calibration import calibration_curve

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    IMB_AVAILABLE = True
except Exception:
    IMB_AVAILABLE = False

def ensure_xgboost():
    try:
        from xgboost import XGBClassifier  # type: ignore
        return XGBClassifier, True
    except Exception:
        pass

    # Try to install into the current interpreter.
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "xgboost"])
        from xgboost import XGBClassifier  # type: ignore
        return XGBClassifier, True
    except Exception:
        pass

    # Fallback to conda python if present.
    conda_python = "/opt/anaconda3/bin/python"
    if os.path.exists(conda_python) and os.path.realpath(sys.executable) != os.path.realpath(conda_python):
        os.execv(conda_python, [conda_python, *sys.argv])

    return None, False


XGBClassifier, XGB_AVAILABLE = ensure_xgboost()

try:
    from IPython.display import display  # type: ignore
except Exception:
    display = None

# Make DataFrame prints show full parameter details
pd.set_option("display.max_colwidth", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
pd.set_option("display.expand_frame_repr", False)

# ==========================================
# 1. SETUP & DATA LOADING
# ==========================================
# Load your datasets (use the script's directory so it works from any CWD)
data_dir = Path(__file__).resolve().parent
repo_root = data_dir.parent


def load_week_csv(week_label):
    candidates = [
        repo_root / "master_datasets" / f"master_week{week_label}.csv",
        data_dir / f"train_week{week_label}.csv",
    ]
    for path in candidates:
        if path.exists():
            print(f"Using dataset: {path}")
            return pd.read_csv(path)
    raise FileNotFoundError(
        f"Could not find week {week_label} dataset. Tried: "
        + ", ".join(str(p) for p in candidates)
    )


df_week4 = load_week_csv(4)
df_week10 = load_week_csv(10)
df_week25 = load_week_csv(25)

SHOW_PLOTS = True
PRINT_INFO = False
TUNING_EXPLANATION_PRINTED = False
CURRENT_LABEL = "overall"
XGB_WARNING_PRINTED = False

# Report asset output
SAVE_REPORT_ASSETS = False
ASSETS_DIR = data_dir.parent / "exports" / "report_assets"

# === Modeling options for extra marks ===
USE_SMOTE = True
USE_FEATURE_SELECTION = True
THRESHOLD_METRIC = "f1"  # "precision", "f1", or "recall" for At-Risk class
CV_SPLITS = 2
GRID_JOBS = -1
CALIBRATE_PROBABILITIES = True
CALIBRATION_METHOD = "sigmoid"  # "sigmoid" (Platt) or "isotonic"

KNN_PARAM_GRID = {
    "classifier__n_neighbors": [3, 5, 7],
    "classifier__weights": ["uniform", "distance"],
    "classifier__metric": ["minkowski"],
}
LOGREG_PARAM_GRID = {
    "classifier__C": [0.1, 1, 10],
}
GAUSSIAN_NB_PARAM_GRID = {}
DT_PARAM_GRID = {
    "classifier__max_depth": [None, 5],
    "classifier__min_samples_split": [2, 5],
    "classifier__min_samples_leaf": [1],
    "classifier__class_weight": [None, "balanced"],
}
RF_PARAM_GRID = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [None, 10],
    "classifier__min_samples_split": [2],
    "classifier__min_samples_leaf": [1],
    "classifier__class_weight": [None, "balanced"],
}
XGB_PARAM_GRID = {
    "classifier__n_estimators": [200],
    "classifier__max_depth": [3, 5],
    "classifier__learning_rate": [0.1],
    "classifier__subsample": [0.8, 1.0],
    "classifier__colsample_bytree": [0.8],
}
FEATURE_K_OPTIONS = [10, "all"]


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def ensure_assets_dir():
    if SAVE_REPORT_ASSETS:
        ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def make_asset_name(title, label=None):
    label_slug = slugify(label or CURRENT_LABEL or "overall")
    title_slug = slugify(title or "table")
    return f"{label_slug}_{title_slug}.png"


def save_figure(fig, name):
    if not SAVE_REPORT_ASSETS:
        return
    ensure_assets_dir()
    path = ASSETS_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")


# ==========================================
# 2. ENGINE A: CLASSIFICATION (KNN + Trees + Logistic + XGBoost)
# ==========================================
def dataset_summary(df, label):
    print("\n" + "=" * 70)
    print(f"DATASET SUMMARY: {label}")
    print("=" * 70)
    global CURRENT_LABEL
    CURRENT_LABEL = label
    dupes = df.duplicated().sum()
    missing = df.isnull().sum()
    missing_nonzero = missing[missing > 0].sort_values(ascending=False)
    cleaned = df.drop_duplicates().dropna()
    summary = pd.DataFrame(
        {
            "rows": [df.shape[0]],
            "columns": [df.shape[1]],
            "unique_students": [df["id_student"].nunique() if "id_student" in df.columns else np.nan],
            "duplicate_rows": [int(dupes)],
            "missing_cells": [int(missing.sum())],
            "cleaned_rows": [len(cleaned)],
        }
    )
    show_df(summary, "Summary Table")
    if not missing_nonzero.empty:
        show_df(missing_nonzero.to_frame(name="missing_count"), "Missing Values (non-zero)")

    return cleaned


def clean_dataset(df):
    return df.drop_duplicates().dropna()


def show_df(df, title=None):
    if title:
        print(f"\n{title}:")
    if display is not None:
        display(df)
    else:
        print(df)


def show_plot(fig, name=None):
    if name:
        save_figure(fig, name)
    fig.tight_layout()
    if SHOW_PLOTS:
        try:
            plt.show()
        except Exception as exc:
            print(f"Plot display skipped: {exc}")
    else:
        plt.close(fig)


def plot_class_balance(balance_df, label):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(
        data=balance_df,
        x="class",
        y="count",
        hue="class",
        legend=False,
        ax=ax,
        palette="Blues_d",
    )
    ax.set_title(f"Class Balance ({label})")
    ax.set_xlabel("")
    ax.set_ylabel("Count")
    for i, row in balance_df.iterrows():
        ax.text(i, row["count"], f'{row["percent"]}%', ha="center", va="bottom")
    show_plot(fig, make_asset_name("class_balance_plot", label))


def run_rfe_feature_ranking(X, y, label, top_n=10, n_select=None):
    numeric = X.select_dtypes(include=[np.number])
    if numeric.empty or y.nunique() < 2:
        return None

    scaled = StandardScaler().fit_transform(numeric)
    feature_count = scaled.shape[1]
    if feature_count < 2:
        return None

    if n_select is None:
        n_select = min(10, feature_count)

    estimator = LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear")
    rfe = RFE(estimator=estimator, n_features_to_select=n_select)
    rfe.fit(scaled, y)

    coef_full = np.full(feature_count, np.nan)
    coef_full[rfe.support_] = rfe.estimator_.coef_.ravel()
    results = pd.DataFrame(
        {
            "feature": numeric.columns,
            "ranking": rfe.ranking_,
            "selected": rfe.support_,
            "coef": coef_full,
            "abs_coef": np.abs(coef_full),
        }
    ).sort_values(["ranking", "abs_coef"], ascending=[True, False])

    top = results.head(top_n)
    show_df(top, f"RFE Feature Ranking (Top {top_n})")

    fig, ax = plt.subplots(figsize=(8, max(3, len(top) * 0.4)))
    sns.barplot(data=top, x="abs_coef", y="feature", ax=ax, palette="viridis")
    ax.set_title(f"RFE Top Features (Magnitude) ({label})")
    ax.set_xlabel("Absolute Coefficient (logistic regression)")
    ax.set_ylabel("")
    show_plot(fig, make_asset_name("rfe_top_features", label))

    fig, ax = plt.subplots(figsize=(8, max(3, len(top) * 0.4)))
    sns.barplot(
        data=top,
        x="coef",
        y="feature",
        ax=ax,
        palette="coolwarm",
        orient="h",
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(f"RFE Top Features (Direction) ({label})")
    ax.set_xlabel("Signed Coefficient (positive = more At-Risk)")
    ax.set_ylabel("")
    show_plot(fig, make_asset_name("rfe_top_features_direction", label))
    return results


def plot_confusion_matrix(cm_df, label, model_name):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_title(f"Confusion Matrix ({model_name} - {label})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    show_plot(fig, make_asset_name(f"confusion_matrix_{model_name}", label))


def plot_confusion_matrix_multiclass(cm_df, label, model_name):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_title(f"Confusion Matrix (Multiclass - {model_name} - {label})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    show_plot(fig, make_asset_name(f"confusion_matrix_multiclass_{model_name}", label))


def feature_diff_table(X, y, top_n=10):
    numeric = X.select_dtypes(include=[np.number])
    if numeric.empty or y.nunique() < 2:
        return None
    means = numeric.groupby(y).mean()
    if 0 not in means.index or 1 not in means.index:
        return None
    diffs = (means.loc[1] - means.loc[0]).abs().sort_values(ascending=False)
    top = diffs.head(top_n).index
    summary = pd.DataFrame(
        {
            "mean_success": means.loc[0, top],
            "mean_at_risk": means.loc[1, top],
            "abs_diff": diffs.loc[top],
        }
    )
    return summary


def plot_feature_diff_heatmap(summary, label):
    if summary is None or summary.empty:
        return
    fig, ax = plt.subplots(figsize=(8, max(3, len(summary) * 0.4)))
    sns.heatmap(summary[["mean_success", "mean_at_risk"]], annot=True, fmt=".2f", cmap="RdBu_r", ax=ax)
    ax.set_title(f"Top Feature Means by Class ({label})")
    show_plot(fig, make_asset_name("feature_diff_heatmap", label))


def build_pipeline(base_model):
    steps = [("scaler", StandardScaler())]
    if USE_SMOTE:
        if IMB_AVAILABLE:
            steps.append(("smote", SMOTE(random_state=42)))
        elif PRINT_INFO:
            print("SMOTE requested but imblearn not installed; skipping SMOTE.")
    if USE_FEATURE_SELECTION:
        steps.append(("select", SelectKBest(mutual_info_classif, k="all")))
    steps.append(("classifier", base_model))
    if USE_SMOTE and IMB_AVAILABLE:
        return ImbPipeline(steps)
    return Pipeline(steps)


def tune_model(X_train, y_train, base_model, param_grid, multiclass=False):
    if USE_FEATURE_SELECTION:
        param_grid = {**param_grid, "select__k": FEATURE_K_OPTIONS}

    if multiclass:
        scorer = make_scorer(f1_score, average="macro", zero_division=0)
    else:
        if THRESHOLD_METRIC == "precision":
            scoring_fn = precision_score
        elif THRESHOLD_METRIC == "recall":
            scoring_fn = recall_score
        else:
            scoring_fn = f1_score
        scorer = make_scorer(scoring_fn, pos_label=1, zero_division=0)
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=42)

    grid = GridSearchCV(
        build_pipeline(base_model),
        param_grid,
        scoring=scorer,
        cv=cv,
        n_jobs=GRID_JOBS,
        verbose=0,
    )
    grid.fit(X_train, y_train)
    return grid.best_estimator_, grid.best_params_, grid.best_score_


def find_best_threshold(estimator, X_train, y_train):
    return 0.5, np.nan


def print_tuning_explanation():
    print("\nTuning explanation:")
    print("- GridSearchCV with Stratified K‑Fold CV keeps class ratios consistent.")
    print(f"- We optimize At‑Risk {THRESHOLD_METRIC.upper()} on CV folds.")
    print("- KNN params: n_neighbors (bias/variance), weights (uniform/distance), metric (distance type).")
    print("- Logistic params: C (regularization strength).")
    print("- Tree params: max_depth, min_samples_split, min_samples_leaf, class_weight.")
    print("- Forest params: n_estimators, max_depth, min_samples_split/leaf, class_weight.")
    print("- GaussianNB: no hyperparameters in this grid (baseline).")
    if XGB_AVAILABLE:
        print("- XGBoost params: n_estimators, max_depth, learning_rate, subsample, colsample_bytree.")
    print("- Best params maximize the chosen At‑Risk metric across folds.")


def print_param_details(model_name, params):
    print(f"\n{model_name} best parameters (expanded):")
    for key, value in params.items():
        print(f"  - {key}: {value}")


def summarize_rfe_features(rfe_results, top_n=5):
    if not rfe_results:
        return
    global CURRENT_LABEL
    CURRENT_LABEL = "overall"
    rows = []
    for label, results in rfe_results.items():
        if results is None or results.empty:
            continue
        top_features = (
            results.sort_values(["ranking", "abs_coef"], ascending=[True, False])
            .head(top_n)["feature"]
            .tolist()
        )
        rows.append({"week": label, "top_features": ", ".join(top_features)})

    if rows:
        df = pd.DataFrame(rows).set_index("week").sort_index()
        show_df(df, f"RFE Top {top_n} Features (by week)")


def class_balance_table(y):
    counts = y.value_counts().reindex([0, 1], fill_value=0)
    perc = (counts / counts.sum() * 100).round(2)
    return pd.DataFrame(
        {
            "class": ["Success (0)", "At Risk (1)"],
            "count": [int(counts.loc[0]), int(counts.loc[1])],
            "percent": [float(perc.loc[0]), float(perc.loc[1])],
        }
    )


def print_class_balance_text(y, mapping, title):
    counts = y.value_counts().reindex(mapping.keys(), fill_value=0)
    perc = (counts / counts.sum() * 100).round(2)
    print(f"\n{title}")
    for key, label in mapping.items():
        if counts.loc[key] == 0:
            continue
        print(f"{key} = {label} ({perc.loc[key]:.2f}%)")


def multiclass_balance_table(y):
    mapping = {
        0: "Distinction (0)",
        1: "Pass (1)",
        2: "Fail (2)",
        3: "Withdrawn (3)",
    }
    counts = y.value_counts().reindex(mapping.keys(), fill_value=0)
    counts = counts[counts > 0]
    perc = (counts / counts.sum() * 100).round(2)
    return pd.DataFrame(
        {
            "class": [mapping[k] for k in counts.index],
            "count": [int(counts.loc[k]) for k in counts.index],
            "percent": [float(perc.loc[k]) for k in counts.index],
        }
    )


def split_summary_table(y_train, y_test):
    def summarize(split_name, y):
        counts = y.value_counts().reindex([0, 1], fill_value=0)
        total = counts.sum()
        at_risk_pct = (counts.loc[1] / total * 100) if total else 0
        return {
            "split": split_name,
            "rows": int(total),
            "success": int(counts.loc[0]),
            "at_risk": int(counts.loc[1]),
            "at_risk_%": round(float(at_risk_pct), 2),
        }

    return pd.DataFrame([summarize("train", y_train), summarize("test", y_test)])


def metrics_table(y_test, preds):
    rows = []
    for model_name, y_pred in preds.items():
        rows.append(
            {
                "model": model_name,
                "accuracy": round(accuracy_score(y_test, y_pred), 4),
                "precision_macro": round(precision_score(y_test, y_pred, average="macro", zero_division=0), 4),
                "recall_macro": round(recall_score(y_test, y_pred, average="macro", zero_division=0), 4),
                "f1_macro": round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4),
                "precision_at_risk": round(precision_score(y_test, y_pred, pos_label=1, zero_division=0), 4),
                "recall_at_risk": round(recall_score(y_test, y_pred, pos_label=1, zero_division=0), 4),
                "f1_at_risk": round(f1_score(y_test, y_pred, pos_label=1, zero_division=0), 4),
            }
        )
    return pd.DataFrame(rows).set_index("model")


def metrics_table_multiclass(y_test, preds):
    rows = []
    for model_name, y_pred in preds.items():
        rows.append(
            {
                "model": model_name,
                "accuracy": round(accuracy_score(y_test, y_pred), 4),
                "precision_macro": round(precision_score(y_test, y_pred, average="macro", zero_division=0), 4),
                "recall_macro": round(recall_score(y_test, y_pred, average="macro", zero_division=0), 4),
                "f1_macro": round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4),
            }
        )
    return pd.DataFrame(rows).set_index("model")


def compare_class_distributions(y_true, y_pred, labels, label_names, title):
    actual_counts = pd.Series(y_true).value_counts().reindex(labels, fill_value=0)
    pred_counts = pd.Series(y_pred).value_counts().reindex(labels, fill_value=0)
    actual_pct = (actual_counts / actual_counts.sum() * 100).round(2)
    pred_pct = (pred_counts / pred_counts.sum() * 100).round(2)
    df = pd.DataFrame(
        {
            "class": [label_names[i] for i in labels],
            "actual_%": [float(actual_pct[i]) for i in labels],
            "predicted_%": [float(pred_pct[i]) for i in labels],
            "difference_%": [float((pred_pct[i] - actual_pct[i]).round(2)) for i in labels],
        }
    )
    show_df(df, title)


def print_confusion(y_test, y_pred, label, model_name):
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    cm_df = pd.DataFrame(
        cm,
        index=["Actual_Success", "Actual_At_Risk"],
        columns=["Pred_Success", "Pred_At_Risk"],
    )
    print(f"\nConfusion Matrix ({model_name} - {label}):")
    print(cm_df)


def run_classification_models(train_df, label):
    print(f"\n--- Starting Engine A: Risk Prediction ({label}) ---")
    global TUNING_EXPLANATION_PRINTED, CURRENT_LABEL
    CURRENT_LABEL = label

    raw_df = train_df.copy()
    raw_df['risk_target'] = raw_df['final_result'].apply(lambda x: 1 if x in ['Fail', 'Withdrawn'] else 0)
    show_df(class_balance_table(raw_df['risk_target']), "Class Balance (raw)")
    print_class_balance_text(
        raw_df['risk_target'],
        {0: "Not at Risk: Pass + Distinction", 1: "At Risk: Fail + Withdrawn"},
        "Target classes (binary):",
    )

    df = dataset_summary(train_df, label).copy()

    # Target Engineering: Binary Classification (0 = Pass/Distinction, 1 = Fail/Withdrawn)
    df['risk_target'] = df['final_result'].apply(lambda x: 1 if x in ['Fail', 'Withdrawn'] else 0)

    # Capture IDs before dropping
    ids = df[['id_student']]

    # Feature Selection
    drop_cols = ['id_student', 'code_presentation', 'code_module', 'final_result', 'risk_target', 'final_score']
    X_class = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()
    y_class = df['risk_target']

    show_df(class_balance_table(y_class), "Class Balance (cleaned)")

    # Train/test split (stratify when both classes exist)
    # MODIFICATION: Added ids to split to generate ids_test for the risk report
    stratify = y_class if y_class.nunique() > 1 else None
    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X_class, y_class, ids, test_size=0.2, random_state=42, stratify=stratify
    )

    show_df(split_summary_table(y_train, y_test), "Train/Test Split Summary")

    # Hyperparameter tuning + SMOTE + feature selection (train only)
    if not TUNING_EXPLANATION_PRINTED:
        print_tuning_explanation()
        TUNING_EXPLANATION_PRINTED = True

    model_specs = {
        "KNN": (KNeighborsClassifier(), KNN_PARAM_GRID),
        "LogisticRegression": (
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                solver="lbfgs",
            ),
            LOGREG_PARAM_GRID,
        ),
        "GaussianNB": (GaussianNB(), GAUSSIAN_NB_PARAM_GRID),
        "DecisionTree": (DecisionTreeClassifier(random_state=42), DT_PARAM_GRID),
        "RandomForest": (RandomForestClassifier(random_state=42, n_jobs=GRID_JOBS), RF_PARAM_GRID),
    }

    global XGB_WARNING_PRINTED
    if XGB_AVAILABLE:
        model_specs["XGBoost"] = (
            XGBClassifier(
                random_state=42,
                objective="binary:logistic",
                eval_metric="logloss",
                n_jobs=GRID_JOBS,
            ),
            XGB_PARAM_GRID,
        )
    elif not XGB_WARNING_PRINTED:
        print("XGBoost is not installed; skipping XGBoost model.")
        XGB_WARNING_PRINTED = True

    tuned_models = {}
    tuning_rows = []
    for name, (base_model, param_grid) in model_specs.items():
        model, params, cv_score = tune_model(X_train, y_train, base_model, param_grid, multiclass=True)
        tuned_models[name] = {"model": model, "params": params, "cv_score": cv_score}
        tuning_rows.append(
            {
                "model": name,
                f"cv_{THRESHOLD_METRIC}": round(cv_score, 4),
                "params": params,
            }
        )

    for name, info in tuned_models.items():
        print_param_details(name, info["params"])

    # Threshold tuning for At-Risk class
    thresholds = {}
    threshold_rows = []
    for name, info in tuned_models.items():
        threshold, thr_score = find_best_threshold(info["model"], X_train, y_train)
        thresholds[name] = threshold
        threshold_rows.append(
            {
                "model": name,
                "threshold": round(threshold, 2),
            }
        )
    threshold_summary = pd.DataFrame(threshold_rows).set_index("model")
    show_df(threshold_summary, "Threshold Tuning Summary")

    preds = {}
    for name, info in tuned_models.items():
        model = info["model"]
        try:
            proba = model.predict_proba(X_test)[:, 1]
            preds[name] = (proba >= thresholds.get(name, 0.5)).astype(int)
        except Exception:
            preds[name] = model.predict(X_test)

    diff_table = feature_diff_table(X_train, y_train, top_n=10)
    if diff_table is not None:
        show_df(diff_table, "Top Feature Differences (At Risk vs Success)")
        plot_feature_diff_heatmap(diff_table, label)
    plot_class_balance(class_balance_table(y_train), label)
    rfe_results = run_rfe_feature_ranking(X_train, y_train, label)

    show_df(metrics_table(y_test, preds), "Metrics Table (Base)")

    if CALIBRATE_PROBABILITIES:
        print("\nCalibration enabled: computing calibrated probabilities and curves.")
        calibrated_preds = {}
        calibrated_proba = {}
        calibration_points = {}
        
        # Ensure results directory exists for risk reports
        os.makedirs("results", exist_ok=True)

        for name, info in tuned_models.items():
            base_model, _ = model_specs[name]
            try:
                calibrated_estimator = build_pipeline(base_model)
                calibrated_estimator.set_params(**info["params"])
                calibrator = CalibratedClassifierCV(
                    calibrated_estimator, method=CALIBRATION_METHOD, cv=CV_SPLITS
                )
                calibrator.fit(X_train, y_train)
                proba = calibrator.predict_proba(X_test)[:, 1]
                calibrated_preds[name] = (proba >= 0.5).astype(int)
                calibrated_proba[name] = proba
                
                # --- START: RISK REPORT GENERATION (User Added) ---
                # Added here inside the loop so we generate a report for EACH model
                
                # Create a dataframe with Student IDs and their calculated Risk Probability
                # ids_test is a DataFrame, use .values to safely assign
                risk_report = pd.DataFrame({
                    'id_student': ids_test['id_student'].values, 
                    'risk_probability': proba,
                    'actual_result': y_test.values
                })

                # "Auto Triage" Logic (Simple rules to sort students)
                conditions = [
                    (risk_report['risk_probability'] > 0.70), # High Risk
                    (risk_report['risk_probability'] > 0.40)  # Medium Risk
                ]
                choices = ['High Priority', 'Monitor']
                risk_report['triage_tier'] = np.select(conditions, choices, default='Safe')

                # Save it
                # Using unique filename for each model
                safe_label = slugify(label)
                safe_model = slugify(name)
                report_path = f"results/risk_report_{safe_label}_{safe_model}.csv"
                risk_report.to_csv(report_path, index=False)
                if name == "XGBoost" or name == "RandomForest": # Print confirmation for top models only to avoid spam
                    print(f"Deployment: Saved risk triage report to {report_path}")
                # --- END: RISK REPORT GENERATION ---

                frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10, strategy="uniform")
                calibration_points[name] = (mean_pred, frac_pos)
            except Exception as exc:
                print(f"Calibration skipped for {name}: {exc}")
                continue
        if calibrated_preds:
            show_df(metrics_table(y_test, calibrated_preds), "Metrics Table (Calibrated)")
        if calibrated_proba:
            for name, proba in calibrated_proba.items():
                print(f"\nCalibrated probabilities (first 10) - {name}:")
                print(pd.Series(proba).head(10).to_string(index=False))
        if calibration_points:
            for name, (mean_pred, frac_pos) in calibration_points.items():
                print(f"\nCalibration curve points - {name}:")
                print(pd.DataFrame({'mean_predicted': mean_pred, 'fraction_positives': frac_pos}).to_string(index=False))
                fig, ax = plt.subplots(figsize=(5, 4))
                ax.plot(mean_pred, frac_pos, marker="o", label=name)
                ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly calibrated")
                ax.set_title(f"Calibration Curve ({name} - {label})")
                ax.set_xlabel("Mean predicted probability")
                ax.set_ylabel("Fraction of positives")
                ax.legend(loc="best", fontsize="small")
                show_plot(fig, make_asset_name(f"calibration_curve_{name}", label))

    for name, y_pred in preds.items():
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        cm_df = pd.DataFrame(
            cm, index=["Actual_Success", "Actual_At_Risk"], columns=["Pred_Success", "Pred_At_Risk"]
        )
        show_df(cm_df, f"Confusion Matrix ({name})")
        plot_confusion_matrix(cm_df, label, name)
        compare_class_distributions(
            y_test,
            y_pred,
            labels=[0, 1],
            label_names={0: "Success", 1: "At Risk"},
            title=f"Actual vs Predicted Class Distribution (Binary - {name} - {label})",
        )

    return df, rfe_results


def run_multiclass_models(train_df, label):
    print(f"\n--- Starting Engine A: Multi-Class Outcome Prediction ({label}) ---")
    global TUNING_EXPLANATION_PRINTED, CURRENT_LABEL
    CURRENT_LABEL = label

    df = dataset_summary(train_df, label).copy()

    class_map = {"Distinction": 0, "Pass": 1, "Fail": 2, "Withdrawn": 3}
    df["multi_target"] = df["final_result"].map(class_map)
    df = df[df["multi_target"].notna()].copy()
    df["multi_target"] = df["multi_target"].astype(int)

    show_df(multiclass_balance_table(df["multi_target"]), "Class Balance (multiclass)")
    print_class_balance_text(
        df["multi_target"],
        {
            0: "Distinction",
            1: "Pass",
            2: "Fail",
            3: "Withdrawn",
        },
        "Target classes (multiclass):",
    )

    present_classes = sorted(df["multi_target"].unique().tolist())
    label_names = {
        0: "Distinction",
        1: "Pass",
        2: "Fail",
        3: "Withdrawn",
    }
    present_label_names = {k: label_names[k] for k in present_classes}

    drop_cols = ["id_student", "code_presentation", "code_module", "final_result", "risk_target", "final_score", "multi_target"]
    X_class = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()
    y_class = df["multi_target"]

    stratify = y_class if y_class.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X_class, y_class, test_size=0.2, random_state=42, stratify=stratify
    )

    model_specs = {
        "KNN": (KNeighborsClassifier(), KNN_PARAM_GRID),
        "LogisticRegression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", solver="lbfgs"),
            LOGREG_PARAM_GRID,
        ),
        "GaussianNB": (GaussianNB(), GAUSSIAN_NB_PARAM_GRID),
        "DecisionTree": (DecisionTreeClassifier(random_state=42), DT_PARAM_GRID),
        "RandomForest": (RandomForestClassifier(random_state=42, n_jobs=GRID_JOBS), RF_PARAM_GRID),
    }

    if XGB_AVAILABLE:
        model_specs["XGBoost"] = (
            XGBClassifier(
                random_state=42,
                objective="multi:softprob",
                num_class=4,
                eval_metric="mlogloss",
                n_jobs=GRID_JOBS,
            ),
            XGB_PARAM_GRID,
        )

    tuned_models = {}
    for name, (base_model, param_grid) in model_specs.items():
        model, params, cv_score = tune_model(X_train, y_train, base_model, param_grid, multiclass=True)
        tuned_models[name] = {"model": model, "params": params, "cv_score": cv_score}

    preds = {}
    for name, info in tuned_models.items():
        model = info["model"]
        preds[name] = model.predict(X_test)

    show_df(metrics_table_multiclass(y_test, preds), "Metrics Table (Multiclass)")

    for name, y_pred in preds.items():
        cm = confusion_matrix(y_test, y_pred, labels=present_classes)
        cm_df = pd.DataFrame(
            cm,
            index=[f"Actual_{present_label_names[k]}" for k in present_classes],
            columns=[f"Pred_{present_label_names[k]}" for k in present_classes],
        )
        show_df(cm_df, f"Confusion Matrix (Multiclass - {name})")
        plot_confusion_matrix_multiclass(cm_df, label, name)
        compare_class_distributions(
            y_test,
            y_pred,
            labels=present_classes,
            label_names=present_label_names,
            title=f"Actual vs Predicted Class Distribution (Multiclass - {name} - {label})",
        )


rfe_results = {}

df_week4_clean, rfe_results["Week 4"] = run_classification_models(df_week4, "Week 4")
df_week10_clean, rfe_results["Week 10"] = run_classification_models(df_week10, "Week 10")
df_week25_clean, rfe_results["Week 25"] = run_classification_models(df_week25, "Week 25")

summarize_rfe_features(rfe_results)

run_multiclass_models(df_week4, "Week 4")
run_multiclass_models(df_week10, "Week 10")
run_multiclass_models(df_week25, "Week 25")
