"""Compare three boosting models with the logistic baselines on validation data."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from evaluate_baselines import prepare_data


def main():
    X_train, X_val, y_train, y_val = prepare_data()
    print("Training customers:", len(y_train))
    print("Validation customers:", len(y_val))
    print("Predictors:", X_train.shape[1])

    models = {
        "Logistic regression": LogisticRegression(max_iter=2000),
        "Weighted logistic": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "XGBoost": XGBClassifier(random_state=42, n_jobs=2),
        "LightGBM": LGBMClassifier(random_state=42, n_jobs=2, verbosity=-1),
        "CatBoost": CatBoostClassifier(random_seed=42, thread_count=2,
                                       verbose=False, allow_writing_files=False)
    }

    scores = {}
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        scores[name] = model.predict_proba(X_val)[:, 1]
        train_score = model.predict_proba(X_train)[:, 1]

        rows.append({
            "Model": name,
            "Train AUC": roc_auc_score(y_train, train_score),
            "Val AUC": roc_auc_score(y_val, scores[name]),
            "Precision": precision_score(y_val, pred),
            "Recall": recall_score(y_val, pred),
            "F1": f1_score(y_val, pred)
        })

    results = pd.DataFrame(rows).set_index("Model")
    print(results.round(4).to_string())

    calls = []
    for name, score in scores.items():
        top = pd.Series(score, index=y_val.index).nlargest(200)
        found = y_val.loc[top.index].sum()
        calls.append({
            "Model": name,
            "Churned": found,
            "Stayed": 200 - found,
            "Precision at 200 (%)": 100 * found / 200
        })

    outreach = pd.DataFrame(calls).set_index("Model")
    print(outreach.to_string())


if __name__ == "__main__":
    main()
