"""
End-to-End ML Deployment Platform
Modules: Data pipeline (Airflow-style), Model training pipeline, CI/CD for ML, Monitoring & drift detection
Tasks: Deploy models automatically, monitor model performance, retrain on new data
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import ks_2samp
import plotly.graph_objects as go
import joblib
import os
import datetime

np.random.seed(42)

# ---------------------------------------------------------------
# 1. Synthetic Data Generator (simulates new data arriving daily)
# ---------------------------------------------------------------
def generate_data(n=1000, drift_level=0.0):
    """drift_level shifts feature distributions to simulate real-world data drift"""
    age = np.random.normal(40 + drift_level * 10, 12, n)
    tenure_months = np.random.normal(24 - drift_level * 5, 10, n)
    monthly_spend = np.random.normal(70 + drift_level * 20, 25, n)
    support_tickets = np.random.poisson(2 + drift_level, n)

    z = (0.9 * support_tickets - 0.06 * tenure_months + 0.02 * (monthly_spend - 70) - 1.0)
    churn_prob = 1 / (1 + np.exp(-z))
    churn = (np.random.rand(n) < churn_prob).astype(int)

    return pd.DataFrame({
        "age": age, "tenure_months": tenure_months,
        "monthly_spend": monthly_spend, "support_tickets": support_tickets,
        "churn": churn
    })

# ---------------------------------------------------------------
# 2. Data Pipeline (Airflow-style stages: ingest -> validate -> transform)
# ---------------------------------------------------------------
class DataPipeline:
    def __init__(self):
        self.scaler = StandardScaler()

    def ingest(self, n=1000, drift_level=0.0):
        print("[Pipeline] Ingesting data...")
        return generate_data(n, drift_level)

    def validate(self, df):
        print("[Pipeline] Validating schema & nulls...")
        required_cols = {"age", "tenure_months", "monthly_spend", "support_tickets", "churn"}
        assert required_cols.issubset(df.columns), "Schema validation failed"
        assert df.isnull().sum().sum() == 0, "Null values detected"
        return True

    def transform(self, df, fit=False):
        print("[Pipeline] Transforming features (scaling)...")
        features = ["age", "tenure_months", "monthly_spend", "support_tickets"]
        scaled = self.scaler.fit_transform(df[features]) if fit else self.scaler.transform(df[features])
        X = pd.DataFrame(scaled, columns=features)
        y = df["churn"].reset_index(drop=True)
        return X, y

# ---------------------------------------------------------------
# 3. Model Training Pipeline
# ---------------------------------------------------------------
class ModelTrainingPipeline:
    def train(self, X, y):
        print("[Training] Fitting RandomForest...")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = {"accuracy": accuracy_score(y_test, preds), "f1": f1_score(y_test, preds)}
        return model, metrics

# ---------------------------------------------------------------
# 4. CI/CD Gate for ML (blocks deployment of models that don't meet quality bar)
# ---------------------------------------------------------------
class CICDGate:
    def __init__(self, min_accuracy=0.70, min_f1=0.55):
        self.min_accuracy = min_accuracy
        self.min_f1 = min_f1

    def check(self, metrics):
        passed = metrics["accuracy"] >= self.min_accuracy and metrics["f1"] >= self.min_f1
        print(f"[CI/CD] Accuracy={metrics['accuracy']:.3f} F1={metrics['f1']:.3f} -> {'PASS' if passed else 'FAIL'}")
        return passed

# ---------------------------------------------------------------
# 5. Model Registry (versioning + automatic deployment)
# ---------------------------------------------------------------
class ModelRegistry:
    def __init__(self, path="./model_registry"):
        self.path = path
        os.makedirs(path, exist_ok=True)
        self.versions = []

    def deploy(self, model, metrics):
        version = len(self.versions) + 1
        filename = f"{self.path}/model_v{version}.joblib"
        joblib.dump(model, filename)
        self.versions.append({"version": version, "timestamp": datetime.datetime.now(), **metrics})
        print(f"[Registry] Deployed model v{version} -> {filename}")
        return version

    def history(self):
        return pd.DataFrame(self.versions)

# ---------------------------------------------------------------
# 6. Monitoring & Drift Detection
# ---------------------------------------------------------------
class DriftMonitor:
    def __init__(self, reference_df):
        self.reference_df = reference_df

    def detect_drift(self, new_df):
        features = ["age", "tenure_months", "monthly_spend", "support_tickets"]
        report = {}
        for f in features:
            stat, p_value = ks_2samp(self.reference_df[f], new_df[f])
            report[f] = {"ks_stat": stat, "p_value": p_value, "drifted": p_value < 0.05}
        return report


# ---------------------------------------------------------------
# 7. Orchestrated Run (simulating days of production)
# ---------------------------------------------------------------
if __name__ == "__main__":
    pipeline = DataPipeline()
    trainer = ModelTrainingPipeline()
    gate = CICDGate()
    registry = ModelRegistry()

    # Initial training on "day 0" data
    train_df = pipeline.ingest(n=2000, drift_level=0.0)
    pipeline.validate(train_df)
    X, y = pipeline.transform(train_df, fit=True)
    model, metrics = trainer.train(X, y)
    if gate.check(metrics):
        registry.deploy(model, metrics)

    monitor = DriftMonitor(train_df)

    # Simulate 6 subsequent "days" with increasing drift
    performance_log, drift_log = [], []
    for day in range(1, 7):
        drift_level = day * 0.15
        new_df = pipeline.ingest(n=500, drift_level=drift_level)
        pipeline.validate(new_df)

        drift_report = monitor.detect_drift(new_df)
        drifted_features = [f for f, r in drift_report.items() if r["drifted"]]
        print(f"\n[Day {day}] Drift detected in: {drifted_features if drifted_features else 'None'}")

        X_new, y_new = pipeline.transform(new_df, fit=False)
        acc = accuracy_score(y_new, model.predict(X_new))
        performance_log.append({"day": day, "accuracy": acc, "n_drifted_features": len(drifted_features)})

        if len(drifted_features) >= 2:
            print(f"[Day {day}] Significant drift -> triggering retrain")
            combined_df = pd.concat([train_df, new_df], ignore_index=True)
            X_r, y_r = pipeline.transform(combined_df, fit=True)
            model, metrics = trainer.train(X_r, y_r)
            if gate.check(metrics):
                registry.deploy(model, metrics)
            train_df = combined_df
            monitor = DriftMonitor(train_df)

        for f, r in drift_report.items():
            drift_log.append({"day": day, "feature": f, "ks_stat": r["ks_stat"], "drifted": r["drifted"]})

    perf_df = pd.DataFrame(performance_log)
    drift_df = pd.DataFrame(drift_log)

    print("\n--- Deployment History ---")
    print(registry.history())

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=perf_df["day"], y=perf_df["accuracy"], mode="lines+markers", name="Live Accuracy"))
    fig.update_layout(title="Model Performance Over Time (with Drift-Triggered Retraining)",
                       xaxis_title="Day", yaxis_title="Accuracy")
    fig.show()

    fig2 = go.Figure()
    for feature in drift_df["feature"].unique():
        sub = drift_df[drift_df["feature"] == feature]
        fig2.add_trace(go.Scatter(x=sub["day"], y=sub["ks_stat"], mode="lines+markers", name=feature))
    fig2.update_layout(title="Feature Drift (KS Statistic) Over Time", xaxis_title="Day", yaxis_title="KS Statistic")
    fig2.show()