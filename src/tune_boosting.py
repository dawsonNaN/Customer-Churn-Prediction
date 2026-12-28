"""Tune boosted trees on the training set and compare validation results."""

from pathlib import Path
import duckdb
import optuna
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_data():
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

    return X_train, X_val, y_train, y_val


def scale_data(train, valid):
    """Fit the scaler on the current training rows only."""
    train, valid = train.copy(), valid.copy()
    cols = ["tenure", "monthly_charges", "total_charges"]
    scaler = StandardScaler()
    train[cols] = scaler.fit_transform(train[cols])
    valid[cols] = scaler.transform(valid[cols])
    return train, valid


def make_model(name, params):
    if name == "XGBoost":
        return XGBClassifier(random_state=42, n_jobs=2, **params)
    if name == "LightGBM":
        return LGBMClassifier(random_state=42, n_jobs=2, verbosity=-1, **params)
    if name == "CatBoost":
        return CatBoostClassifier(random_seed=42, thread_count=2, verbose=False,
                                  allow_writing_files=False, **params)
    raise ValueError(name)


def tune(name, X_train, y_train, trials=12):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def objective(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 50, 250, step=50)
        }

        aucs = []
        for fit, holdout in folds.split(X_train, y_train):
            model = make_model(name, params)
            train, valid = scale_data(X_train.iloc[fit], X_train.iloc[holdout])
            model.fit(train, y_train.iloc[fit])
            score = model.predict_proba(valid)[:, 1]
            aucs.append(roc_auc_score(y_train.iloc[holdout], score))

        return sum(aucs) / len(aucs)

    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=5)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=trials)
    return study


def evaluate(model, X_train, X_val, y_train, y_val):
    model.fit(X_train, y_train)
    train_score = model.predict_proba(X_train)[:, 1]
    score = model.predict_proba(X_val)[:, 1]
    pred = model.predict(X_val)
    top = pd.Series(score, index=y_val.index).nlargest(200)

    return {
        "Train AUC": roc_auc_score(y_train, train_score),
        "Val AUC": roc_auc_score(y_val, score),
        "Precision": precision_score(y_val, pred),
        "Recall": recall_score(y_val, pred),
        "F1": f1_score(y_val, pred),
        "Found in 200": int(y_val.loc[top.index].sum())
    }


def main():
    X_train, X_val, y_train, y_val = load_data()
    best = {}
    for name in ["XGBoost", "LightGBM", "CatBoost"]:
        study = tune(name, X_train, y_train)
        best[name] = study.best_params
        print(name, round(study.best_value, 4), study.best_params, flush=True)

    X_train, X_val = scale_data(X_train, X_val)
    results = {}
    for label, weight in [("Logistic", None), ("Weighted logistic", "balanced")]:
        model = LogisticRegression(max_iter=2000, class_weight=weight)
        results[label] = evaluate(model, X_train, X_val, y_train, y_val)

    for name, params in best.items():
        for stage, settings in [("Default", {}), ("Tuned", params)]:
            model = make_model(name, settings)
            results[name + " " + stage] = evaluate(model, X_train, X_val, y_train, y_val)

    print(pd.DataFrame.from_dict(results, orient="index").round(4).to_string())


if __name__ == "__main__":
    main()
