import os
import joblib
import mlflow
import pandas as pd
import xgboost as xgb
from sklearn.compose import make_column_transformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

NUMERIC_FEATURES = [
    "Age",
    "CityTier",
    "DurationOfPitch",
    "NumberOfPersonVisiting",
    "NumberOfFollowups",
    "PreferredPropertyStar",
    "NumberOfTrips",
    "Passport",
    "PitchSatisfactionScore",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "MonthlyIncome",
]

NOMINAL_FEATURES = [
    "TypeofContact",
    "Occupation",
    "Gender",
    "MaritalStatus",
]

ORDINAL_FEATURES = [
    "ProductPitched",
    "Designation",
]

ORDINAL_CATEGORIES = [
    ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"],
    ["Executive", "Manager", "Senior Manager", "AVP", "VP"],
]

MODEL_OUTPUT_PATH = "tourism_project/deployment/best_tourism_model_v1.joblib"


def train_and_evaluate() -> None:
    Xtrain = pd.read_csv("Xtrain.csv")
    Xtest = pd.read_csv("Xtest.csv")
    ytrain = pd.read_csv("ytrain.csv").squeeze()
    ytest = pd.read_csv("ytest.csv").squeeze()

    # Compute class weight ratio for imbalanced target
    neg_count = int((ytrain == 0).sum())
    pos_count = int((ytrain == 1).sum())
    scale_pos_weight = round(neg_count / max(pos_count, 1), 2)

    preprocessor = make_column_transformer(
        (StandardScaler(), NUMERIC_FEATURES),
        (OneHotEncoder(handle_unknown="ignore"), NOMINAL_FEATURES),
        (
            OrdinalEncoder(
                categories=ORDINAL_CATEGORIES,
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ),
            ORDINAL_FEATURES,
        ),
    )

    xgb_model = xgb.XGBClassifier(
        random_state=42,
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
    )

    pipeline = make_pipeline(preprocessor, xgb_model)

    # Compact grid so the pipeline runs fast on GitHub Actions
    param_grid = {
        "xgbclassifier__n_estimators": [50, 100],
        "xgbclassifier__max_depth": [3, 5],
        "xgbclassifier__learning_rate": [0.05, 0.1],
    }

    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("Tourism-Package-Prediction")

    with mlflow.start_run():
        grid_search = GridSearchCV(
            pipeline,
            param_grid=param_grid,
            cv=5,
            scoring="f1",
            n_jobs=-1,
        )
        grid_search.fit(Xtrain, ytrain)

        # Log each hyperparameter combination as a nested MLflow run
        results = grid_search.cv_results_
        for i in range(len(results["params"])):
            param_set = results["params"][i]
            mean_score = results["mean_test_score"][i]
            std_score = results["std_test_score"][i]
            with mlflow.start_run(nested=True):
                mlflow.log_params(param_set)
                mlflow.log_metric("mean_test_score", mean_score)
                mlflow.log_metric("std_test_score", std_score)

        best_model = grid_search.best_estimator_
        mlflow.log_params(grid_search.best_params_)
        mlflow.log_param("scale_pos_weight", scale_pos_weight)

        y_pred_train = best_model.predict(Xtrain)
        y_pred_test = best_model.predict(Xtest)
        y_prob_test = best_model.predict_proba(Xtest)[:, 1]

        metrics = {
            "train_accuracy": accuracy_score(ytrain, y_pred_train),
            "train_precision": precision_score(ytrain, y_pred_train, zero_division=0),
            "train_recall": recall_score(ytrain, y_pred_train, zero_division=0),
            "train_f1": f1_score(ytrain, y_pred_train, zero_division=0),
            "test_accuracy": accuracy_score(ytest, y_pred_test),
            "test_precision": precision_score(ytest, y_pred_test, zero_division=0),
            "test_recall": recall_score(ytest, y_pred_test, zero_division=0),
            "test_f1": f1_score(ytest, y_pred_test, zero_division=0),
            "test_roc_auc": roc_auc_score(ytest, y_prob_test),
        }
        mlflow.log_metrics(metrics)

        print("Best Parameters:", grid_search.best_params_)
        print("\nTest Classification Report:")
        print(classification_report(ytest, y_pred_test))
        print("Logged Metrics:", metrics)

        os.makedirs(os.path.dirname(MODEL_OUTPUT_PATH), exist_ok=True)
        joblib.dump(best_model, MODEL_OUTPUT_PATH)
        mlflow.log_artifact(MODEL_OUTPUT_PATH, artifact_path="model")
        print(f"Saved best model to {MODEL_OUTPUT_PATH}")


if __name__ == "__main__":
    train_and_evaluate()
