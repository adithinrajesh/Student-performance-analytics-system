import os
import numpy as np
import pandas as pd
import optuna
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

NUMERIC_FEATURES = [
    "studied_credits_capped",
    "final_score",
    "total_clicks",
    "days_to_first_vle_access",
    "last_activity",
    "active_weeks",
    "max_daily_clicks",
    "activity_types_used",
    "avg_clicks_per_active_week",
    "days_since_last_activity",
    "weekly_click_trend",
    "submitted_assessments",
    "assessment_score_mean",
    "assessment_submission_delay_mean",
    "assessment_weight",
    "completion_rate"
]

# ---------------- SPLIT FUNCTION ----------------
def split_function(df: pd.DataFrame, target_column: str):
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return train_test_split(X, y, test_size=0.2, random_state=42)


# ---------------- BASELINE MODEL ----------------
def baseline_model(X_train, X_test, y_train, y_test):
    dummy = DummyRegressor(strategy="mean")
    dummy.fit(X_train, y_train)
    y_pred = dummy.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("\nBaseline DummyRegressor:")
    print(f"MAE: {mae:.3f}, RMSE: {rmse:.3f}, R2: {r2:.3f}")

    return {"MAE": mae, "RMSE": rmse, "R2": r2}


# ---------------- PREPROCESSOR ----------------
def build_preprocessor(X_train, target_column=None):
    exclude = [target_column] if target_column else []
    numeric_features = detect_numeric_continuous_columns(X_train, exclude_columns=exclude)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", "passthrough", [c for c in X_train.columns if c not in numeric_features])
        ]
    )
    return preprocessor

def detect_numeric_continuous_columns(df, exclude_columns=[]):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    continuous_cols = [
        col for col in numeric_cols 
        if col not in exclude_columns and df[col].nunique() > 2
    ]
    return continuous_cols



# ---------------- OPTUNA OBJECTIVE ----------------
def objective(trial, X_train, y_train):
    model_type = trial.suggest_categorical(
        "model_type", ["random_forest", "linear_regression", "gradient_boosting"]
    )

    preprocessor = build_preprocessor(X_train)

    if model_type == "random_forest":
        model = RandomForestRegressor(
            n_estimators=trial.suggest_int("rf_n_estimators", 200, 800),
            max_depth=trial.suggest_categorical("rf_max_depth", [None, 10, 20, 30]),
            min_samples_split=trial.suggest_int("rf_min_samples_split", 2, 15),
            min_samples_leaf=trial.suggest_int("rf_min_samples_leaf", 1, 10),
            max_features=trial.suggest_categorical("rf_max_features", ["sqrt", "log2", None]),
            bootstrap=trial.suggest_categorical("rf_bootstrap", [True, False]),
            random_state=42,
            n_jobs=-1
        )
    elif model_type == "linear_regression":
        model = LinearRegression()
    elif model_type == "gradient_boosting":
        model = GradientBoostingRegressor(
            n_estimators=trial.suggest_int("gb_n_estimators", 100, 500),
            learning_rate=trial.suggest_float("gb_learning_rate", 0.01, 0.2),
            max_depth=trial.suggest_int("gb_max_depth", 2, 6),
            subsample=trial.suggest_float("gb_subsample", 0.6, 1.0),
            random_state=42
        )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    score = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1).mean()
    return score


# ---------------- OPTIMIZATION ----------------
def regression_optuna(X_train, X_test, y_train, y_test, save_dir):

    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    study.optimize(lambda trial: objective(trial, X_train, y_train), n_trials=50, show_progress_bar=True)

    print("\nBest Parameters:")
    print(study.best_params)

    best_model_type = study.best_params["model_type"]
    preprocessor = build_preprocessor(X_train)

    # Build final model
    if best_model_type == "random_forest":
        best_model = RandomForestRegressor(
            n_estimators=study.best_params["rf_n_estimators"],
            max_depth=study.best_params["rf_max_depth"],
            min_samples_split=study.best_params["rf_min_samples_split"],
            min_samples_leaf=study.best_params["rf_min_samples_leaf"],
            max_features=study.best_params["rf_max_features"],
            bootstrap=study.best_params["rf_bootstrap"],
            random_state=42,
            n_jobs=-1
        )
    elif best_model_type == "linear_regression":
        best_model = LinearRegression()
    elif best_model_type == "gradient_boosting":
        best_model = GradientBoostingRegressor(
            n_estimators=study.best_params["gb_n_estimators"],
            learning_rate=study.best_params["gb_learning_rate"],
            max_depth=study.best_params["gb_max_depth"],
            subsample=study.best_params["gb_subsample"],
            random_state=42
        )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", best_model)
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("\nFinal Test Metrics:")
    print(f"Model: {best_model_type}")
    print(f"MAE: {mae:.3f}, RMSE: {rmse:.3f}, R2: {r2:.3f}")

    # Save outputs to folder
    joblib.dump(pipeline, os.path.join(save_dir, "best_regression_model.pkl"))
    joblib.dump(study, os.path.join(save_dir, "optuna_study.pkl"))
    study.trials_dataframe().to_csv(os.path.join(save_dir, "optuna_trials.csv"), index=False)

    results_df = pd.DataFrame([{
        "Model": best_model_type,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }])
    results_df.to_csv(os.path.join(save_dir, "regression_results.csv"), index=False)

    return pipeline, y_pred, best_model_type


# ---------------- VISUALIZATION ----------------
def regression_visualisation(y_test, y_pred, save_dir):

    residuals = y_test - y_pred

    plt.figure()
    plt.scatter(y_test, y_pred, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()])
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title("Predicted vs Actual")
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "predicted_vs_actual.png"))
    plt.show()

    plt.figure()
    plt.scatter(y_pred, residuals, alpha=0.6)
    plt.axhline(0)
    plt.xlabel("Predicted")
    plt.ylabel("Residual")
    plt.title("Residual Plot")
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "residual_plot.png"))
    plt.show()

    plt.figure()
    plt.hist(residuals, bins=30)
    plt.title("Residual Distribution")
    plt.xlabel("Residual")
    plt.ylabel("Frequency")
    plt.savefig(os.path.join(save_dir, "residual_distribution.png"))
    plt.show()


# ---------------- FEATURE IMPORTANCE ----------------
def regression_analysis(model_pipeline, X_train, y_train, save_dir):

    r = permutation_importance(model_pipeline, X_train, y_train, n_repeats=10, random_state=42, n_jobs=-1)
    importances = pd.Series(r.importances_mean, index=X_train.columns).sort_values(ascending=False)

    plt.figure(figsize=(10, 5))
    importances.plot(kind="bar")
    plt.ylabel("Permutation Importance")
    plt.title("Feature Importance")
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "permutation_feature_importance.png"))
    plt.show()


# ---------------- MAIN PIPELINE ----------------
def run_model(df: pd.DataFrame, target_column: str, csv_file_name: str):

    if df.empty:
        raise ValueError("Input dataframe is empty")
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found")

    # Create folder for this CSV
    save_dir = f"{csv_file_name}_model"
    os.makedirs(save_dir, exist_ok=True)

    # Split data
    X_train, X_test, y_train, y_test = split_function(df, target_column)

    # Baseline
    baseline_model(X_train, X_test, y_train, y_test)

    # Optimized model
    model_pipeline, y_pred, best_model_type = regression_optuna(X_train, X_test, y_train, y_test, save_dir)

    print(f"Best model saved in folder: {save_dir}")

    # Plots
    regression_visualisation(y_test, y_pred, save_dir)

    # Feature importance
    regression_analysis(model_pipeline, X_train, y_train, save_dir)

    return model_pipeline

def main():
    # Load dataset
    df = pd.read_csv("master_datasets/master_week25.csv")
    target_column = "final_score"
    
    # Keep identifiers for reporting
    identifiers = df[["id_student", "code_presentation"]].copy()
    
    # Drop identifiers from model input
    df_model = df.drop(columns=["id_student", "code_presentation", "final_result"])
    
    # Run regression model pipeline
    model_pipeline = run_model(df_model, target_column, csv_file_name="week25")
    
    # Generate predictions for reporting
    X = df_model.drop(columns=[target_column])
    predicted_scores = model_pipeline.predict(X)
    
    # Combine predictions with identifiers for early-warning report
    report = identifiers.copy()
    report["predicted_final_score"] = predicted_scores
    
    # Save report to CSV
    report_folder = "week25_model"  # matches the folder created in run_model
    report_path = f"{report_folder}/early_warning_predictions.csv"
    report.to_csv(report_path, index=False)
    
    print(f"Early warning report saved to: {report_path}")


if __name__ == "__main__":
    main()