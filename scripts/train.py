import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import argparse
import joblib
import os
import json
import sys

os.environ["MLFLOW_TRACKING_URI"] = "file:./mlruns"

NAME = "K. Jayanth"
ROLL = "2022BCS0020"

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, default="rf")
parser.add_argument("--n_estimators", type=int, default=100)
parser.add_argument("--max_depth", type=int, default=10)
parser.add_argument("--feature_subset", type=str, default="all")
parser.add_argument("--dataset", type=str, default="v2")

if "ipykernel" in sys.modules:
    args = parser.parse_args(args=[])
else:
    args = parser.parse_args()

experiment_name = "2022BCS0020_experiment"
mlflow.set_experiment(experiment_name)

dataset_file = "data/WineQT_v2.csv" if args.dataset == "v2" else "data/WineQT_v1.csv"
if not os.path.exists(dataset_file):
    raise FileNotFoundError(f"Dataset file not found: {dataset_file}")
df = pd.read_csv(dataset_file)

df['quality'] = df['quality'].apply(lambda x: 1 if x >= 6 else 0)

if args.feature_subset == "reduced":
    X = df[['alcohol', 'pH', 'sulphates', 'citric acid']]
else:
    X = df.drop("quality", axis=1)
y = df['quality']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

if args.model.lower() == "rf":
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=42
    )
else:
    model = LogisticRegression(max_iter=1000)

with mlflow.start_run():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/model.pkl")

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    mlflow.log_param("model", args.model)
    mlflow.log_param("dataset", args.dataset)
    mlflow.log_param("n_estimators", args.n_estimators)
    mlflow.log_param("max_depth", args.max_depth)
    mlflow.log_param("feature_subset", args.feature_subset)

    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_score", f1)

    mlflow.sklearn.log_model(model, "model")

    metrics = {
        "accuracy": acc,
        "f1_score": f1,
        "name": NAME,
        "roll_number": ROLL
    }
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("Run complete!")
    print(f"Accuracy: {acc:.4f}, F1: {f1:.4f}")