from pathlib import Path
import re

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
from matplotlib.patches import Ellipse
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
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, mutual_info_classif

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    IMB_AVAILABLE = True
except Exception:
    IMB_AVAILABLE = False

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

# Report asset output
SAVE_REPORT_ASSETS = False
ASSETS_DIR = data_dir.parent / "exports" / "report_assets"

# === Modeling options for extra marks ===
USE_SMOTE = True
USE_FEATURE_SELECTION = True
THRESHOLD_METRIC = "f1"  # "f1" or "recall" for At-Risk class
CV_SPLITS = 2
GRID_JOBS = 1

KNN_PARAM_GRID = {
    "classifier__n_neighbors": [3, 5, 7],
    "classifier__weights": ["uniform", "distance"],
    "classifier__metric": ["minkowski"],
}
SVM_PARAM_GRID = {
    "classifier__C": [0.1, 1],
    "classifier__gamma": ["scale"],
    "classifier__kernel": ["rbf", "linear"],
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


def compute_final_score_ignore_missing():
    sa_path = data_dir.parent / "data" / "raw_data" / "studentAssessment.csv"
    assess_path = data_dir.parent / "data" / "raw_data" / "assessments.csv"

    if not sa_path.exists() or not assess_path.exists():
        if PRINT_INFO:
            print("\nFinal score: raw assessment files not found.")
        return None

    sa = pd.read_csv(sa_path)
    assess = pd.read_csv(assess_path)

    required_sa = {"id_student", "id_assessment", "score"}
    required_assess = {"id_assessment", "code_module", "code_presentation", "weight"}
    if not required_sa.issubset(sa.columns) or not required_assess.issubset(assess.columns):
        if PRINT_INFO:
            print("\nFinal score: required columns not found in raw assessment files.")
        return None

    sa = sa.copy()
    assess = assess.copy()
    sa["score"] = pd.to_numeric(sa["score"], errors="coerce")
    assess["weight"] = pd.to_numeric(assess["weight"], errors="coerce")

    merged = sa.merge(
        assess[["id_assessment", "code_module", "code_presentation", "weight"]],
        on="id_assessment",
        how="inner",
    )

    # Ignore missing submissions by using only submitted assessments in the denominator
    merged["weighted_score"] = merged["score"] * merged["weight"]
    agg = merged.groupby(
        ["id_student", "code_module", "code_presentation"], as_index=False
    ).agg(weighted_sum=("weighted_score", "sum"), weight_sum=("weight", "sum"))
    agg["final_score"] = agg["weighted_sum"] / agg["weight_sum"]

    if PRINT_INFO:
        print(f"\nFinal score computed for {len(agg)} student-module records (ignoring missing submissions).")
    return agg[["id_student", "code_module", "code_presentation", "final_score"]]


def attach_final_score(df, final_score_df):
    if final_score_df is None:
        return df

    module_cols = [c for c in df.columns if c.startswith("code_module_")]
    if module_cols:
        code_module = df[module_cols].idxmax(axis=1).str.replace("code_module_", "", regex=False)
        df = df.copy()
        df["code_module"] = code_module
    elif "code_module" not in df.columns:
        if PRINT_INFO:
            print("Final score: cannot infer code_module for merge.")
        return df

    if "id_student" not in df.columns or "code_presentation" not in df.columns:
        if PRINT_INFO:
            print("Final score: missing id_student or code_presentation for merge.")
        return df

    merged = df.merge(final_score_df, on=["id_student", "code_module", "code_presentation"], how="left")
    missing = merged["final_score"].isna().sum()
    if missing > 0 and PRINT_INFO:
        print(f"Final score: {missing} rows missing final_score (no submissions).")
    return merged


# New master datasets already include final_score, so skip recomputation/merge.
final_score_df = None

print("--- Data Loading Complete ---")

# ==========================================
# 2. ENGINE A: CLASSIFICATION (KNN + SVM)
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


def plot_pca_scatter(X, y, label):
    numeric = X.select_dtypes(include=[np.number])
    if numeric.empty:
        return None
    scaled = StandardScaler().fit_transform(numeric)
    pca = PCA(n_components=2, random_state=42)
    comps = pca.fit_transform(scaled)
    df_plot = pd.DataFrame(
        {"PC1": comps[:, 0], "PC2": comps[:, 1], "class": y.map({0: "Success", 1: "At Risk"})}
    )
    var1, var2 = pca.explained_variance_ratio_[:2]
    if len(df_plot) > 1000:
        df_plot = df_plot.sample(1000, random_state=42)
    fig, ax = plt.subplots(figsize=(6, 5))
    palette = {"Success": "#1f77b4", "At Risk": "#ff7f0e"}
    sns.scatterplot(data=df_plot, x="PC1", y="PC2", hue="class", alpha=0.6, s=20, ax=ax, palette=palette)
    ax.set_title(f"PCA Scatter ({label})")
    ax.set_xlabel(f"PC1 ({var1:.1%} variance)")
    ax.set_ylabel(f"PC2 ({var2:.1%} variance)")

    # Centroids and confidence ellipses
    separation = np.nan
    centroids = {}
    spreads = {}
    for class_name in ["Success", "At Risk"]:
        pts = df_plot[df_plot["class"] == class_name][["PC1", "PC2"]].to_numpy()
        if len(pts) < 2:
            continue
        centroid = pts.mean(axis=0)
        centroids[class_name] = centroid
        spreads[class_name] = np.mean(np.linalg.norm(pts - centroid, axis=1))
        ax.scatter(
            centroid[0],
            centroid[1],
            marker="X",
            s=120,
            edgecolor="black",
            linewidth=0.6,
            color=palette.get(class_name, "gray"),
            label=f"{class_name} centroid",
        )

        cov = np.cov(pts, rowvar=False)
        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]
        vals = vals[order]
        vecs = vecs[:, order]
        angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
        width, height = 2 * 2.0 * np.sqrt(vals)  # 2-std ellipse
        ellipse = Ellipse(
            xy=centroid,
            width=width,
            height=height,
            angle=angle,
            alpha=0.15,
            edgecolor="black",
            facecolor=palette.get(class_name, "gray"),
        )
        ax.add_patch(ellipse)

    if "Success" in centroids and "At Risk" in centroids:
        dist = np.linalg.norm(centroids["Success"] - centroids["At Risk"])
        denom = spreads.get("Success", 0) + spreads.get("At Risk", 0)
        separation = dist / denom if denom > 0 else np.nan

    ax.legend(loc="best", fontsize="small")
    show_plot(fig, make_asset_name("pca_scatter", label))
    return {"variance_pc1": var1, "variance_pc2": var2, "separation": separation}


def plot_confusion_matrix(cm_df, label, model_name):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_title(f"Confusion Matrix ({model_name} - {label})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    show_plot(fig, make_asset_name(f"confusion_matrix_{model_name}", label))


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


def tune_model(X_train, y_train, base_model, param_grid):
    if USE_FEATURE_SELECTION:
        param_grid = {**param_grid, "select__k": FEATURE_K_OPTIONS}

    scoring_fn = recall_score if THRESHOLD_METRIC == "recall" else f1_score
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
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=42)
    try:
        proba = cross_val_predict(
            estimator, X_train, y_train, cv=cv, method="predict_proba", n_jobs=GRID_JOBS
        )[:, 1]
    except Exception:
        return 0.5

    thresholds = np.linspace(0.1, 0.9, 9)
    best_t = 0.5
    best_score = -1.0
    for t in thresholds:
        preds = (proba >= t).astype(int)
        if THRESHOLD_METRIC == "recall":
            score = recall_score(y_train, preds, pos_label=1, zero_division=0)
        else:
            score = f1_score(y_train, preds, pos_label=1, zero_division=0)
        if score > best_score:
            best_score = score
            best_t = t
    return best_t, best_score


def print_tuning_explanation():
    print("\nTuning explanation:")
    print("- GridSearchCV with Stratified K‑Fold CV keeps class ratios consistent.")
    print(f"- We optimize At‑Risk {THRESHOLD_METRIC.upper()} on CV folds.")
    print("- KNN params: n_neighbors (bias/variance), weights (uniform/distance), metric (distance type).")
    print("- SVM params: C (regularization), gamma (kernel influence), kernel (linear/RBF).")
    print("- Best params maximize the chosen At‑Risk metric across folds.")


def print_param_details(model_name, params):
    print(f"\n{model_name} best parameters (expanded):")
    for key, value in params.items():
        print(f"  - {key}: {value}")


def summarize_pca_separation(pca_results):
    if not pca_results:
        return
    global CURRENT_LABEL
    CURRENT_LABEL = "overall"
    rows = []
    for label, metrics in pca_results.items():
        rows.append(
            {
                "week": label,
                "pc1_variance": round(metrics["variance_pc1"] * 100, 2),
                "pc2_variance": round(metrics["variance_pc2"] * 100, 2),
                "separation_score": round(metrics["separation"], 4) if not np.isnan(metrics["separation"]) else np.nan,
            }
        )
    df = pd.DataFrame(rows).set_index("week").sort_index()
    show_df(df, "PCA Separation Summary (higher = more separation)")

    if df["separation_score"].notna().any():
        best = df["separation_score"].idxmax()
        worst = df["separation_score"].idxmin()
        print(
            f"\nPCA Summary: Strongest separation appears in {best}, weakest in {worst}. "
            "This suggests later weeks may provide clearer separation between Success and At‑Risk students."
        )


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


def print_confusion(y_test, y_pred, label, model_name):
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    cm_df = pd.DataFrame(
        cm,
        index=["Actual_Success", "Actual_At_Risk"],
        columns=["Pred_Success", "Pred_At_Risk"],
    )
    print(f"\nConfusion Matrix ({model_name} - {label}):")
    print(cm_df)


def run_knn_svm_classification(train_df, label):
    print(f"\n--- Starting Engine A: Risk Prediction ({label}) ---")
    global TUNING_EXPLANATION_PRINTED, CURRENT_LABEL
    CURRENT_LABEL = label

    raw_df = train_df.copy()
    raw_df['risk_target'] = raw_df['final_result'].apply(lambda x: 1 if x in ['Fail', 'Withdrawn'] else 0)
    show_df(class_balance_table(raw_df['risk_target']), "Class Balance (raw)")

    df = dataset_summary(train_df, label).copy()

    # Target Engineering: Binary Classification (0 = Pass/Distinction, 1 = Fail/Withdrawn)
    df['risk_target'] = df['final_result'].apply(lambda x: 1 if x in ['Fail', 'Withdrawn'] else 0)

    # Feature Selection
    drop_cols = ['id_student', 'code_presentation', 'code_module', 'final_result', 'risk_target', 'final_score']
    X_class = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()
    y_class = df['risk_target']

    show_df(class_balance_table(y_class), "Class Balance (cleaned)")

    # Train/test split (stratify when both classes exist)
    stratify = y_class if y_class.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X_class, y_class, test_size=0.2, random_state=42, stratify=stratify
    )

    show_df(split_summary_table(y_train, y_test), "Train/Test Split Summary")

    # Hyperparameter tuning + SMOTE + feature selection (train only)
    if not TUNING_EXPLANATION_PRINTED:
        print_tuning_explanation()
        TUNING_EXPLANATION_PRINTED = True
    knn_base = KNeighborsClassifier()
    knn_model, knn_params, knn_cv = tune_model(X_train, y_train, knn_base, KNN_PARAM_GRID)

    svm_base = SVC(class_weight="balanced", probability=True)
    svm_model, svm_params, svm_cv = tune_model(X_train, y_train, svm_base, SVM_PARAM_GRID)

    tuning_summary = pd.DataFrame(
        [
            {"model": "KNN", **knn_params, f"cv_{THRESHOLD_METRIC}": round(knn_cv, 4)},
            {"model": "SVM", **svm_params, f"cv_{THRESHOLD_METRIC}": round(svm_cv, 4)},
        ]
    ).set_index("model")
    show_df(tuning_summary, "Tuning Summary (full parameters)")
    print_param_details("KNN", knn_params)
    print_param_details("SVM", svm_params)

    # Threshold tuning for At-Risk class
    knn_threshold, knn_thr_score = find_best_threshold(knn_model, X_train, y_train)
    svm_threshold, svm_thr_score = find_best_threshold(svm_model, X_train, y_train)
    threshold_summary = pd.DataFrame(
        [
            {"model": "KNN", "threshold": round(knn_threshold, 2), f"train_{THRESHOLD_METRIC}": round(knn_thr_score, 4)},
            {"model": "SVM", "threshold": round(svm_threshold, 2), f"train_{THRESHOLD_METRIC}": round(svm_thr_score, 4)},
        ]
    ).set_index("model")
    show_df(threshold_summary, "Threshold Tuning Summary")

    knn_proba = knn_model.predict_proba(X_test)[:, 1]
    svm_proba = svm_model.predict_proba(X_test)[:, 1]
    knn_pred = (knn_proba >= knn_threshold).astype(int)
    svm_pred = (svm_proba >= svm_threshold).astype(int)

    diff_table = feature_diff_table(X_train, y_train, top_n=10)
    if diff_table is not None:
        show_df(diff_table, "Top Feature Differences (At Risk vs Success)")
        plot_feature_diff_heatmap(diff_table, label)
    plot_class_balance(class_balance_table(y_train), label)
    pca_metrics = plot_pca_scatter(X_train, y_train, label)

    show_df(metrics_table(y_test, {"KNN": knn_pred, "SVM": svm_pred}), "Metrics Table")

    cm_knn = confusion_matrix(y_test, knn_pred, labels=[0, 1])
    cm_svm = confusion_matrix(y_test, svm_pred, labels=[0, 1])
    cm_knn_df = pd.DataFrame(
        cm_knn, index=["Actual_Success", "Actual_At_Risk"], columns=["Pred_Success", "Pred_At_Risk"]
    )
    cm_svm_df = pd.DataFrame(
        cm_svm, index=["Actual_Success", "Actual_At_Risk"], columns=["Pred_Success", "Pred_At_Risk"]
    )

    show_df(cm_knn_df, "Confusion Matrix (KNN)")
    show_df(cm_svm_df, "Confusion Matrix (SVM)")

    plot_confusion_matrix(cm_knn_df, label, "KNN")
    plot_confusion_matrix(cm_svm_df, label, "SVM")

    return df, pca_metrics


pca_results = {}

df_week4_clean, pca_results["Week 4"] = run_knn_svm_classification(df_week4, "Week 4")
df_week10_clean, pca_results["Week 10"] = run_knn_svm_classification(df_week10, "Week 10")
df_week25_clean, pca_results["Week 25"] = run_knn_svm_classification(df_week25, "Week 25")

summarize_pca_separation(pca_results)
