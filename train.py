import os
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mlflow import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, ConfusionMatrixDisplay

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050")
EXPERIMENT_NAME = "titanic-rf"
MODEL_NAME = "titanic-survival-model"
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]
SEED = 42

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

df = pd.read_csv("data/titanic.csv")

# sex to numbers, model cant use text
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

X = df[FEATURES]
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

# 177 ages are missing, fill with median from train part
age_median = X_train["Age"].median()
X_train = X_train.fillna({"Age": age_median})
X_test = X_test.fillna({"Age": age_median})

param_sets = [
    {"n_estimators": 10, "max_depth": 2},
    {"n_estimators": 50, "max_depth": 4},
    {"n_estimators": 100, "max_depth": 6},
    {"n_estimators": 200, "max_depth": None},
]

best_f1 = 0
best_run_id = None
best_model = None

for params in param_sets:
    run_name = f"rf_{params['n_estimators']}_depth{params['max_depth']}"
    with mlflow.start_run(run_name=run_name) as run:
        model = RandomForestClassifier(**params, random_state=SEED)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)

        mlflow.log_params(params)
        mlflow.log_param("random_state", SEED)
        mlflow.log_param("features", FEATURES)

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1", f1)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)

        fig, ax = plt.subplots()
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=["died", "survived"], ax=ax)
        ax.set_title(run_name)
        mlflow.log_figure(fig, "confusion_matrix.png")
        plt.close(fig)

        joblib.dump(model, "model.joblib")
        mlflow.log_artifact("model.joblib")

        # skops_trusted_types is needed in new mlflow for random forest
        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_train.head(3),
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        print(f"{run_name}: accuracy={acc:.3f} f1={f1:.3f}")

        if f1 > best_f1:
            best_f1 = f1
            best_run_id = run.info.run_id
            best_model = model
            best_name = run_name

print("best run:", best_name, "f1 =", round(best_f1, 3))

# register the best model
result = mlflow.register_model(f"runs:/{best_run_id}/model", MODEL_NAME)
print("registered", MODEL_NAME, "version", result.version)

client = MlflowClient()
client.update_model_version(MODEL_NAME, result.version, description=f"{best_name}, f1={best_f1:.3f}")
client.set_registered_model_alias(MODEL_NAME, "production", result.version)
print("alias production -> version", result.version)

# save best model locally, api uses it if mlflow is off
joblib.dump(best_model, "model.joblib")
