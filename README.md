# Customer Purchase Prediction

Applied binary classification pipeline comparing logistic regression and XGBoost on the public Kaggle dataset `rabieelkharoua/predict-customer-purchase-behavior-dataset` (target `PurchaseStatus`). The workflow screens predictors with Weight of Evidence and Information Value (WOE/IV), trains both classifiers with 5-fold stratified cross-validation, evaluates them with ROC-AUC and a unit-economics profit matrix, generates SHAP explanations, and exports artifacts to a Streamlit scoring interface.

Built in August 2025 as the final project for FINAN 6520 (Financial Programming in Python) at the University of Utah by Group 5 (Rachel Frandsen, Julio Cruz, Darrell Day, Nasandelger Namkhai).

## Pipeline overview

```mermaid
flowchart LR
    K["Kaggle CSV"] --> Q["Data quality + correlation"]
    Q --> W["WOE/IV screening (WOE.py)"]
    W -->|"drop Gender, ProductCategory"| S["70/30 stratified split + StandardScaler"]
    S --> LR["Logistic Regression (5-fold CV)"]
    S --> XG["XGBoost (early stop + 5-fold CV)"]
    LR --> EV["ROC-AUC + unit-economics profit + SHAP"]
    XG --> EV
    EV --> ST["streamlit_assets/ -> app.py"]
```

## Model comparison design

Benchmark numbers are generated fresh during each training run and written to `output_<YYYYMMDD_HHMMSS>/model_comparison_report.txt` and `project_summary_enhanced.txt` (no static scores are checked into git).

| Component | Configuration in `CustomerPurchaseBehavior.py` | Output artifacts |
|---|---|---|
| Feature screening | `WOE.py` monotonic Spearman quantile binning (numeric) + category binning + missing-value bin; drops low-IV `Gender` and `ProductCategory` | `IV_analysis.xlsx`, `correlation_matrix.png` |
| Logistic regression | `LogisticRegression(solver="lbfgs", max_iter=1000, class_weight="balanced")`, 5-fold `StratifiedKFold` ROC-AUC | `model_coefficients.xlsx`, `feature_importance.png`, ROC/CM/SHAP plots |
| XGBoost | `xgb.train` (`binary:logistic`, `max_depth=4`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`, L1/L2, early stopping) + 5-fold `xgb.cv` | ROC/CM/SHAP plots, `xgboost_model.pkl` |
| Ensemble & decision rule | Probability average `(P_LR + P_XGB) / 2`; comparison report recommends XGBoost when test ROC-AUC exceeds logistic regression by > 0.05 | `model_comparison_report.txt`, `customer_predictions_enhanced.xlsx` |
| Illustrative profit matrix | False positive: -$10 marketing cost; false negative: -$50 missed sale; true positive: +$100 conversion | `model_evaluation_*.txt` |

## Quick start

Requires Python 3.11 (`requirements.txt` pins the verified test environment).

### Run offline tests and lint (no Kaggle credentials required)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt ruff
ruff check --select E9,F .
pytest test_models.py -v
```

### Run full Kaggle training pipeline and Streamlit app

1. Download your API token (`kaggle.json`) from Kaggle Settings -> API -> Create New Token.
2. Save it to `~/.kaggle/kaggle.json` with `chmod 600 ~/.kaggle/kaggle.json`.
3. Run training and link the latest output directory for `app.py`:

```bash
python CustomerPurchaseBehavior.py
ln -sfn output_<timestamp> output_latest
streamlit run app.py
```

## Repository layout

| File | Purpose |
|---|---|
| `CustomerPurchaseBehavior.py` | End-to-end training pipeline (`main()` guarded for safe import), evaluation, SHAP plots, and asset export |
| `WOE.py` | Weight of Evidence and Information Value binning module (adapted from [Sundar0989/WOE-and-IV](https://github.com/Sundar0989/WOE-and-IV)) |
| `app.py` | Streamlit interactive scoring app reading `output_latest/streamlit_assets/` |
| `test_models.py` | Offline `pytest` suite covering WOE/IV, preprocessing, model training, persistence, edge cases, and latency thresholds |
| `requirements.txt` | Pinned Python 3.11 dependency set |
| `.github/workflows/ci.yml` | GitHub Actions workflow running `ruff` and `pytest test_models.py -v` on push and pull request |

## Provenance and license

Originally published August 2025 under Darrell Day's University of Utah student account (`dday-source/Customer-Purchase-Prediction`) and preserved here with full commit history. Licensed under MIT. See [`LICENSE`](LICENSE).
