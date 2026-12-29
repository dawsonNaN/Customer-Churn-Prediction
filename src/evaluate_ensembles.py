"""Compare the tuned trees, three ensembles and two logistic baselines."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold
from tune_boosting import load_data, make_model, scale_data


# Fixed settings from the training search in Notebook 11.
PARAMS = {
    "XGBoost": dict(max_depth=2, learning_rate=0.06362837413646634, n_estimators=150),
    "LightGBM": dict(max_depth=2, learning_rate=0.06362837413646634, n_estimators=150),
    "CatBoost": dict(max_depth=4, learning_rate=0.04276489325392208, n_estimators=150)
}


def tree_scores(X_fit, y_fit, X_score):
    train, valid = scale_data(X_fit, X_score)
    scores = pd.DataFrame(index=X_score.index)
    for name, params in PARAMS.items():
        model = make_model(name, params)
        model.fit(train, y_fit)
        scores[name] = model.predict_proba(valid)[:, 1]
    return scores


def fold_scores(X_train, y_train, X_val):
    """Hold each training customer out once. Save fold one for blending."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = pd.DataFrame(index=X_train.index, columns=list(PARAMS), dtype=float)

    for i, (fit, holdout) in enumerate(folds.split(X_train, y_train)):
        X_fit, y_fit = X_train.iloc[fit], y_train.iloc[fit]
        held = X_train.iloc[holdout]

        if i == 0:
            # Use the same three fitted trees for the blend holdout and validation.
            first = tree_scores(X_fit, y_fit, pd.concat([held, X_val]))
            blend_train = first.loc[held.index]
            blend_val = first.loc[X_val.index]
            oof.loc[held.index] = blend_train
        else:
            oof.loc[held.index] = tree_scores(X_fit, y_fit, held)

    assert oof.notna().all().all()
    return oof, blend_train, blend_val


def combine(train_scores, y_train, valid_scores):
    model = LogisticRegression(max_iter=2000)
    model.fit(train_scores, y_train.loc[train_scores.index])
    return model.predict_proba(valid_scores)[:, 1]


def logistic_scores(X_train, y_train, X_val):
    train, valid = scale_data(X_train, X_val)
    scores = pd.DataFrame(index=X_val.index)
    for name, weight in [("Logistic", None), ("Weighted logistic", "balanced")]:
        model = LogisticRegression(max_iter=2000, class_weight=weight)
        model.fit(train, y_train)
        scores[name] = model.predict_proba(valid)[:, 1]
    return scores


def evaluate(scores, y_val):
    assert scores.index.equals(y_val.index)
    assert scores.notna().all().all()
    rows = []
    for name, score in scores.items():
        pred = (score > 0.50).astype(int)
        top = score.nlargest(200).index
        found = int(y_val.loc[top].sum())
        rows.append({
            "Model": name,
            "ROC AUC": roc_auc_score(y_val, score),
            "Precision": precision_score(y_val, pred, zero_division=0),
            "Recall": recall_score(y_val, pred),
            "F1": f1_score(y_val, pred),
            "Found in 200": found,
            "Precision@200 (%)": 100 * found / 200
        })
    return pd.DataFrame(rows).set_index("Model")


def main():
    X_train, X_val, y_train, y_val = load_data()
    trees = tree_scores(X_train, y_train, X_val)
    oof, blend_train, blend_val = fold_scores(X_train, y_train, X_val)

    scores = logistic_scores(X_train, y_train, X_val)
    scores = pd.concat([scores, trees], axis=1)
    scores["Equal average"] = trees.mean(axis=1)
    scores["Blending"] = combine(blend_train, y_train, blend_val)
    scores["Stacking"] = combine(oof, y_train, trees)

    print("Training score correlations")
    print(oof.corr().round(3).to_string())
    print("\nValidation results")
    print(evaluate(scores, y_val).round(4).to_string())


if __name__ == "__main__":
    main()
