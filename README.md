# Customer churn | Who should get the next 200 calls?

**The top 200 customers ranked by the model included 132 who churned.** A random list of the same size would include about 53 on average. The ranking identified **2.48 times as many churners** as expected by chance for the same call budget.

[Final model](notebooks/13_final_model_evaluation.ipynb) · [Test results](results/test_metrics_13.csv) · [Customer segments](notebooks/15_customer_segmentation.ipynb) · [Run the project](#run-the-project)

## The retention decision

Suppose a telecom retention team can make 200 calls this week. It needs a short list of customers and a reason to start each conversation. This case study uses historical churn labels to see how well a risk ranking would have targeted that list.

Of 1,057 customers held out for testing, 281 churned. The choice of contact rule changes how many people the team needs to reach.

| Contact rule | Calls | Churners identified | Precision | Share of all churners found |
|---|---:|---:|---:|---:|
| **Highest 200 scores** | **200** | **132** | **66.0%** | **47.0%** |
| Score above 0.50 | 459 | 223 | 48.6% | 79.4% |

A fixed cutoff would require 259 more calls to reach 91 more customers who left. With the assumed limit of 200 calls, the ranked list is feasible but misses 149 churners. The data contain no outreach outcomes, so the number of cancellations a call could prevent remains unknown.

## What should the team ask?

**Start with the first few bills.** Across the full sample, 1,869 of 7,043 customers churned (26.54%). Among customers on month-to-month contracts with up to a year of service and monthly bills of at least $70 but below $100, 557 of 810 churned (68.77%). This group accounted for nearly 30% of all departures.

A separate [segmentation analysis](results/segment_profiles_15.csv) grouped customers by tenure, monthly charges and internet add-ons. In the two higher-bill groups, churn was 47.39% among shorter-tenure customers and 15.45% among longer-tenure customers. The longer-tenure group actually paid more on average.

![Observed churn rates for four customer segments based on tenure, monthly charges and internet add-ons](results/segment_churn_15.png)

**Proposed pilot.** Randomly assign eligible new customers near the top of the list to a bill review or usual service. During the review, ask whether the bill matched the quoted price and which add-ons the customer uses. Compare 90-day cancellation rates and cost per additional customer retained before expanding the program.

## Why weighted logistic regression?

The primary selection metric was precision at 200. On validation data, weighted logistic regression found 141 churners in the top 200, ordinary logistic regression found 140 and blending found 136. Blending ranked highest by overall ROC AUC (0.8529). The one-customer lead over ordinary logistic regression was small, and the weighted model offered a straightforward way to explain individual scores.

| Sample | Customers | Use |
|---|---:|---|
| Training | 4,930 | Fit preprocessing and models, tune tree models |
| Validation | 1,056 | Compare rankings under the 200-call limit |
| Test | 1,057 | Evaluate the chosen model and contact rule |

The [final model](notebooks/13_final_model_evaluation.ipynb) used 25 predictors and reached **0.8311 test ROC AUC**. Its scores are used for ranking and have not been calibrated as individual probabilities. The split was stratified by churn with seed 42. All three groups came from one snapshot, so a later customer cohort is needed to check performance over time.

## How the data moves

Python loads the original CSVs into DuckDB and runs the SQL transformations. The customer analysis reads Gold. The separate support analysis reads the cleaned ticket table in Silver. Both use read-only connections.

```mermaid
flowchart TD
    A["Telco CSV"] -->|Load as text| B["Bronze · 7,043 customers"]
    C["Support CSV"] -->|Load as text| D["Bronze · 8,469 tickets"]
    B -->|Clean fields and charges| E["Silver · customers"]
    D -->|Parse dates and ratings| F["Silver · tickets"]
    F -->|Summarize service issues| G["Support analysis · 02"]
    E -->|Add tenure groups| H["Gold · one row per customer"]
    H -->|Compare churn rates| I["Customer EDA · 01"]
    H -->|Prepare features| J["Model comparison · 03–12"]
    J -->|Evaluate and explain| K["Final model · 13–14"]
    H -->|Group customers| L["Segmentation · 15"]
    K -->|Compare risk and billing| L
```

| Layer | Checks on the supplied data |
|---|---|
| [Bronze](sql/02_bronze_checks.sql) | Both row counts matched the CSVs. Customer and ticket IDs were complete and unique. |
| [Silver](sql/04_silver_checks.sql) | Row counts were unchanged. All 11 blank total charges belonged to customers with zero tenure and were set to zero. |
| [Gold](sql/06_gold_checks.sql) | All 7,043 customer IDs matched Silver. No missing or changed churn labels and no unknown tenure groups. |

**Support analysis.** The ticket dataset has no reliable key linking it to the Telco accounts. [Notebook 02](notebooks/02_support_ticket_analysis.ipynb) therefore looks at the support queue independently. It found 692 open critical tickets without a recorded first response. Among the 2,769 tickets with both timestamps, 1,365 showed resolution before first response, so service speed comparisons were excluded.

## Run the project

Use Python 3.11 or 3.12 in a fresh environment. Download the two CSVs and place them in a local `raw/` folder at the project root. The Telco file is a snapshot with no dated observation window. Recorded first responses in the support file span May 31 to June 2, 2023.

| Dataset | Local path | Source key |
|---|---|---|
| [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) | `raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` | `customerID` |
| [Customer Support Ticket Dataset](https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset) | `raw/customer_support_tickets.csv` | `Ticket ID` |

From the project root, run the following commands.

```bash
python -m pip install -r requirements.txt
python -c "from pathlib import Path; Path('data').mkdir(exist_ok=True)"
python etl/run_pipeline.py
python -m jupyterlab
```

The [pipeline](etl/run_pipeline.py) creates or refreshes the tables in `data/churn.duckdb`. Disconnect SQLTools before rebuilding if it holds a file lock. In VS Code, open the notebooks with the same Python environment. The numbered SQL checks linked above can also be run separately.

**Shortest route to the results.** Run Notebook 13, then 14 and 15. They call [Notebook 05](notebooks/05_split_and_scaling.ipynb) automatically. Notebook 13 saves the fitted model locally for the other two notebooks. Rebuild it in the same environment before loading it. Aggregate tables and charts are in [results](results/).

| Analysis | Files |
|---|---|
| Customer and support exploration | [01](notebooks/01_gold_eda.ipynb) · [02](notebooks/02_support_ticket_analysis.ipynb) |
| Features, encoding and split | [Feature SQL](sql/07_customer_features.sql) · [03](notebooks/03_feature_engineering.ipynb) · [04](notebooks/04_feature_encoding.ipynb) · [05](notebooks/05_split_and_scaling.ipynb) |
| Collinearity, feature selection and class imbalance | [06](notebooks/06_multicollinearity.ipynb) · [07](notebooks/07_feature_selection.ipynb) · [08](notebooks/08_class_imbalance.ipynb) |
| Baselines, boosting, tuning and ensembles | [09](notebooks/09_baseline_models.ipynb) · [10](notebooks/10_advanced_models.ipynb) · [11](notebooks/11_hyperparameter_tuning.ipynb) · [12](notebooks/12_model_ensembles.ipynb) |
| Final evaluation, interpretation and segmentation | [13](notebooks/13_final_model_evaluation.ipynb) · [14](notebooks/14_model_interpretation.ipynb) · [15](notebooks/15_customer_segmentation.ipynb) |

For a terminal comparison, run `python src/evaluate_baselines.py` or `python src/evaluate_boosting.py` after the database build. Tree model scores may vary slightly across platforms and package versions.
