"""Train and evaluate the four baseline models on the validation split.

Run after building the Gold table with etl/run_pipeline.py.
The database is opened read-only. The script prints aggregate results.
"""

from pathlib import Path
import duckdb
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import confusion_matrix


def prepare_data():
    """Use the same predictors and customer split as Notebook 05."""
    root = Path(__file__).resolve().parents[1]
    db = root / "data" / "churn.duckdb"
    sql_path = root / "sql" / "07_customer_features.sql"
    sql = sql_path.read_text(encoding="utf-8-sig")

    with duckdb.connect(str(db), read_only=True) as con:
        df = con.execute(sql).df()

    assert len(df) > 0
    assert df.isna().sum().sum() == 0
    assert df["customer_id"].is_unique
    assert (df["customer_id"].str.strip() != "").all()
    assert df["churn"].isin([True, False]).all()

    df = df.set_index("customer_id").sort_index()
    X = df.drop(columns="churn")
    y = df["churn"].astype(int)

    encoded = X.copy()
    yes_no = ["partner", "dependents", "phone_service", "paperless_billing"]

    for col in yes_no:
        encoded[col] = X[col].map({"No": 0, "Yes": 1})

    encoded["male"] = X["gender"].map({"Female": 0, "Male": 1})
    encoded = encoded.drop(columns="gender")

    addons = [
        "online_security", "online_backup", "device_protection",
        "tech_support", "streaming_tv", "streaming_movies"
    ]

    for col in addons:
        encoded[col] = X[col].map({"Yes": 1, "No": 0, "No internet service": 0})

    encoded["multiple_lines"] = X["multiple_lines"].map({
        "Yes": 1, "No": 0, "No phone service": 0
    })

    categories = {
        "contract": ["Month-to-month", "One year", "Two year"],
        "internet_service": ["DSL", "Fiber optic", "No"],
        "payment_method": [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ]
    }

    for col, values in categories.items():
        assert X[col].isin(values).all(), col
        encoded[col] = pd.Categorical(X[col], categories=values)

    X_encoded = pd.get_dummies(
        encoded, columns=list(categories), drop_first=True, dtype=int
    )

    # The payment and subscription columns already contain these two totals.
    X_linear = X_encoded.drop(columns=["is_autopay", "internet_addon_count"])

    assert X_linear.isna().sum().sum() == 0
    assert X_linear.select_dtypes(exclude="number").empty
    assert X_linear.index.equals(y.index)

    # Keep the second half of the holdout for final testing.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_linear, y, test_size=0.30, stratify=y, random_state=42
    )

    X_val, _, y_val, _ = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    scale_cols = ["tenure", "monthly_charges", "total_charges"]

    scaler = StandardScaler()
    scaler.fit(X_train[scale_cols])

    X_train_scaled = X_train.copy()
    X_val_scaled = X_val.copy()

    X_train_scaled[scale_cols] = scaler.transform(X_train[scale_cols])
    X_val_scaled[scale_cols] = scaler.transform(X_val[scale_cols])
    return X_train_scaled, X_val_scaled, y_train, y_val


def main():
    X_train_scaled, X_val_scaled, y_train, y_val = prepare_data()
    assert X_train_scaled.index.equals(y_train.index)
    assert X_val_scaled.index.equals(y_val.index)
    assert X_train_scaled.index.intersection(X_val_scaled.index).empty
    assert "churn" not in X_train_scaled.columns

    print("Training customers:", len(y_train))
    print("Validation customers:", len(y_val))
    print("Churners in validation:", y_val.sum())
    print("Predictors:", X_train_scaled.shape[1])

    models = {
        "Logistic regression": LogisticRegression(max_iter=2000),
        "Weighted logistic regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Decision tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=30, random_state=42),
        "Weighted decision tree": DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=30, class_weight="balanced", random_state=42
        )
    }

    scores = {}
    predictions = {}

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        scores[name] = model.predict_proba(X_val_scaled)[:, 1]
        predictions[name] = model.predict(X_val_scaled)

    rows = []
    for name in models:
        pred = predictions[name]
        rows.append({
            "Model": name,
            "Precision": precision_score(y_val, pred),
            "Recall": recall_score(y_val, pred),
            "F1": f1_score(y_val, pred),
            "ROC AUC": roc_auc_score(y_val, scores[name])
        })

    results = pd.DataFrame(rows).set_index("Model")
    print(results.round(4).to_string())

    counts = []
    for name, pred in predictions.items():
        tn, fp, fn, tp = confusion_matrix(y_val, pred).ravel()
        counts.append({
            "Model": name, "Flagged": tp + fp, "Found": tp,
            "Missed": fn, "False alarms": fp
        })

    calls = pd.DataFrame(counts).set_index("Model")
    assert (calls["Found"] + calls["Missed"] == y_val.sum()).all()
    print("\n" + calls.to_string())

    outreach = []
    for name, score in scores.items():
        ranking = pd.Series(score, index=y_val.index)
        top = ranking.nlargest(200)
        found = y_val.loc[top.index].sum()
        outreach.append({
            "Model": name, "Found in 200": found,
            "Precision (%)": 100 * found / 200,
            "Tied at cutoff": (ranking == top.min()).sum()
        })

    print("\n" + pd.DataFrame(outreach).set_index("Model").to_string())


if __name__ == "__main__":
    main()
