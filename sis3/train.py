import os
import json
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
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, ConfusionMatrixDisplay

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050")
EXPERIMENT_NAME = "bank-marketing-rf"
MODEL_NAME = "bank-subscription-model"
TEST_SIZE = 0.2
SEED = 42

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

# same dataset as in sis2
df = pd.read_csv("data/bank-full.csv", sep=";")

# duration is only known after the call so its not fair to use it
# day, month, contact removed to keep the form in the app shorter
df = df.drop(columns=["duration", "day", "month", "contact"])

y = df["y"].map({"no": 0, "yes": 1})
X = df.drop(columns="y")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
)

# one hot encoding like in sis2
cat_cols = X_train.select_dtypes(exclude="number").columns.tolist()
X_train = pd.get_dummies(X_train, columns=cat_cols, drop_first=True, dtype=int)
X_test = pd.get_dummies(X_test, columns=cat_cols, drop_first=True, dtype=int)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# api needs these columns to build the same table for one client
columns = X_train.columns.tolist()
with open("columns.json", "w") as f:
    json.dump(columns, f)

print("train:", X_train.shape, "test:", X_test.shape)

param_sets = [
    {"n_estimators": 50, "max_depth": 5, "min_samples_leaf": 1},
    {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 5},
    {"n_estimators": 150, "max_depth": 14, "min_samples_leaf": 5},
    {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1},
]

best_f1 = -1
best_run_id = None
best_model = None

for params in param_sets:
    run_name = f"rf_{params['n_estimators']}_depth{params['max_depth']}_leaf{params['min_samples_leaf']}"
    with mlflow.start_run(run_name=run_name) as run:
        # balanced because only ~12% of clients said yes
        model = RandomForestClassifier(**params, class_weight="balanced", random_state=SEED, n_jobs=-1)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)

        mlflow.log_params(params)
        mlflow.log_param("class_weight", "balanced")
        mlflow.log_param("test_size", TEST_SIZE)
        mlflow.log_param("random_state", SEED)

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1", f1)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("roc_auc", auc)

        fig, ax = plt.subplots()
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=["no", "yes"], ax=ax)
        ax.set_title(run_name)
        mlflow.log_figure(fig, "confusion_matrix.png")
        plt.close(fig)

        joblib.dump(model, "model.joblib")
        mlflow.log_artifact("model.joblib")
        mlflow.log_artifact("columns.json")

        # trusted types thing is needed in new mlflow versions for random forest
        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_train.head(3),
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        print(f"{run_name}: accuracy={acc:.3f} f1={f1:.3f} recall={rec:.3f} roc_auc={auc:.3f}")

        if f1 > best_f1:
            best_f1 = f1
            best_run_id = run.info.run_id
            best_model = model
            best_name = run_name

print("\nbest run:", best_name, "f1 =", round(best_f1, 3))

# register best model in model registry
result = mlflow.register_model(f"runs:/{best_run_id}/model", MODEL_NAME)
print("registered", MODEL_NAME, "version", result.version)

client = MlflowClient()
client.update_model_version(
    name=MODEL_NAME,
    version=result.version,
    description=f"{best_name}, f1={best_f1:.3f}",
)
client.set_registered_model_alias(MODEL_NAME, "production", result.version)
print("alias production -> version", result.version)

# save best model locally too (api uses it if mlflow is off)
joblib.dump(best_model, "model.joblib")
