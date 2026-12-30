"""Compare customer segments using the read-only Gold feature query."""
from pathlib import Path

import duckdb
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


FEATURES = ["tenure", "monthly_charges", "internet_addon_count"]


def compare_clusters(customers):
    x = StandardScaler().fit_transform(customers[FEATURES])
    rows = []
    for k in range(2, 7):
        labels = KMeans(n_clusters=k, n_init=20, random_state=42).fit_predict(x)
        score = silhouette_score(x, labels, sample_size=2500, random_state=42)
        rows.append(["K-Means", f"k={k}", k, 0, score])
        if k == 4:
            four_groups = labels
    for eps in [0.30, 0.40, 0.50, 0.60]:
        labels = DBSCAN(eps=eps, min_samples=10).fit_predict(x)
        keep = labels != -1
        groups = len(set(labels[keep]))
        score = None
        if 1 < groups < keep.sum():
            score = silhouette_score(x[keep], labels[keep], sample_size=2500, random_state=42)
        rows.append(["DBSCAN", f"eps={eps:.2f}", groups, int((~keep).sum()), score])

    comparison = pd.DataFrame(rows, columns=["Method", "Setting", "Groups", "Unassigned", "Silhouette"])
    return comparison, four_groups


def describe_segments(customers, labels):
    # Use the cluster averages to name the groups. Cluster numbers can change.
    centers = customers.groupby(labels)[FEATURES].mean()
    names = {}
    for group, center in centers.iterrows():
        tenure = "Shorter tenure" if center.tenure < customers.tenure.mean() else "Longer tenure"
        bill = "lower bill" if center.monthly_charges < customers.monthly_charges.mean() else "higher bill"
        names[group] = f"{tenure}, {bill}"

    if len(set(names.values())) != 4:
        raise ValueError("Review cluster averages before naming the four segments.")

    segment = pd.Series(labels, index=customers.index, name="Segment").map(names)
    profile = customers.groupby(segment).agg(
        customers=("churn", "size"),
        avg_months=("tenure", "mean"),
        avg_bill=("monthly_charges", "mean"),
        avg_addons=("internet_addon_count", "mean"),
        churners=("churn", "sum"))
    profile["churn_pct"] = 100 * profile.churners / profile.customers
    return segment, profile.sort_values("churn_pct", ascending=False)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sql = (root / "sql" / "07_customer_features.sql").read_text(encoding="utf-8-sig")
    with duckdb.connect(str(root / "data" / "churn.duckdb"), read_only=True) as con:
        customers = con.execute(sql).df().set_index("customer_id").sort_index()
    assert customers.index.is_unique and customers.index.notna().all()
    assert not customers[FEATURES + ["churn"]].isna().any().any()
    comparison, labels = compare_clusters(customers)
    segment, profile = describe_segments(customers, labels)
    print(comparison.round(3).to_string(index=False))
    print(profile.round(2).to_string())
    results = root / "results"
    results.mkdir(exist_ok=True)
    comparison.round(4).to_csv(results / "cluster_comparison_15.csv", index=False)
    profile.round(2).to_csv(results / "segment_profiles_15.csv")
