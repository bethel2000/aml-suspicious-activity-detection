# AML/CTF Suspicious Activity Detection

A machine learning pipeline for detecting **money laundering and terrorist financing** (AML/CTF) from banking transaction data and Know Your Customer (KYC) records.

## Motivation

Financial institutions are required to identify and report suspicious transactions to combat money laundering and terrorist financing. Manual review is slow and expensive — investigators can only review a fraction of customers. This project builds an automated scoring system that flags the highest-risk customers for priority review, using transaction behavioural patterns and customer demographics.

## Architecture

The model uses a **stacked ensemble** that combines unsupervised anomaly detection with supervised classification:

```
┌────────────────────────────────────────────────────┐
│  Layer 1: Isolation Forest (Unsupervised)          │
│  Trained on ALL ~61K customers                     │
│  → Learns "normal" behaviour, scores each customer │
├────────────────────────────────────────────────────┤
│  Layer 2: XGBoost + SMOTE (Supervised)             │
│  Trained on 1,000 labeled customers                │
│  → Uses engineered features + anomaly scores       │
├────────────────────────────────────────────────────┤
│  Layer 3: Threshold Tuning                         │
│  → Optimizes F1 via Precision-Recall analysis      │
└────────────────────────────────────────────────────┘
```

**Why this approach?** Only 1,000 out of ~61K customers have labels, and only 10 of those are confirmed suspicious (1% positive rate). A purely supervised model would waste the ~60K unlabeled customers entirely. The Isolation Forest leverages the full population to learn what "normal" looks like, then feeds that signal into the supervised layer.

## Dataset

The project uses synthetic data from [Kaggle's AML transaction dataset](https://www.kaggle.com/), consisting of:

**Transaction data (~5.9M rows across 7 channels):**

| Channel | Rows | Key Features |
|---|---|---|
| Card | ~3.55M | merchant category, e-commerce flag, country |
| EFT | ~1.07M | amount, direction |
| EMT | ~846K | amount, direction |
| Cheque | ~240K | amount, direction |
| ABM | ~186K | cash indicator, location |
| Wire | ~5K | amount, direction |
| Western Union | ~2K | amount, direction |

**KYC data:**
- 53,099 individual customers (age, income, occupation, marital status)
- 8,311 small business customers (industry, employee count, sales, business age)

**Labels:** 1,000 customers reviewed — 990 clean, 10 suspicious.

## Engineered Features

Over 40 features are computed at the customer level, including:

- **Volume & frequency** — total transactions, active days, transactions per active day
- **Amount statistics** — mean, median, max, std, coefficient of variation
- **Behavioural flags** — late-night transaction %, weekend %, round amounts, near-threshold amounts ($8K–$10K, a common structuring range)
- **Channel diversity** — number of distinct channels used, per-channel counts and amounts
- **Card-specific** — e-commerce ratio, international transaction count, unique merchant count
- **ABM-specific** — cash withdrawal ratio
- **Velocity** — max/avg/std of daily transaction counts and amounts
- **Anomaly score** — Isolation Forest output trained on the full ~61K customer population

## Results

### Cross-Validated Performance (5-Fold Stratified CV)

| Metric | Value |
|---|---|
| Precision (suspicious class) | 0.045 |
| Recall (suspicious class) | 0.400 |
| F1 Score (suspicious class) | 0.081 |
| Optimal Decision Threshold | 0.032 |

### Confusion Matrix (at optimal threshold)

|  | Predicted Clean | Predicted Suspicious |
|---|---|---|
| **Actually Clean** | 905 | 85 |
| **Actually Suspicious** | 6 | 4 |

The model catches **4 out of 10** suspicious customers at the tuned threshold, with 85 false positives. In an AML context, this means investigators would review ~89 flagged customers to find 4 true positives — a significant reduction from reviewing the full population.

### Ablation Study — Value of Anomaly Detection Layer

| Model | AUC-PR |
|---|---|
| Baseline (XGBoost only) | 0.021 |
| Stacked Ensemble (+ Isolation Forest) | 0.032 |
| **Improvement** | **+51.5%** |

The anomaly detection layer provides a substantial relative improvement, validating the stacked architecture even with extremely limited positive samples.

### Honest Assessment

The absolute performance is low. This is a direct consequence of having **only 10 positive examples** in the labeled set — a fundamental data limitation, not a modeling limitation. With 10 positives split across 5 CV folds (2 per fold), no model can learn robust decision boundaries. The Isolation Forest also flagged 0/10 suspicious customers as anomalies, indicating that suspicious transaction patterns in this dataset don't differ dramatically from the general population in terms of simple statistical outliers.

**What would improve results:**
- More labeled data (even 100 positives would transform performance)
- Expert-defined rule-based features (e.g., known structuring patterns)
- Semi-supervised learning techniques (e.g., label propagation)
- Graph-based features (transaction networks between customers)

## Project Structure

```
aml-suspicious-activity-detection/
├── README.md
├── .gitignore
├── requirements.txt
├── notebooks/
│   ├── 01_transaction_data_cleaning.ipynb
│   ├── 02_kyc_label_cleaning.ipynb
│   ├── 03_merging_feature_engineering.ipynb
│   └── 04_model_training.ipynb
└── data/
    └── (place CSV files here — not tracked by Git)
```

**Execution order:** Run notebooks 01 and 02 first (either order), then 03, then 04.

## Setup

**1. Install dependencies:**

```bash
pip install -r requirements.txt
```

**2. Download the data** from Kaggle and place all CSV files in the `data/` folder:
- `card_1.csv` through `card_10.csv`
- `eft_1.csv` through `eft_3.csv`
- `emt_1.csv` through `emt_3.csv`
- `westernunion.csv`, `wire.csv`, `cheque.csv`, `abm.csv`
- `kyc_individual.csv`, `kyc_smallbusiness.csv`
- `kyc_occupation_codes.csv`, `kyc_industry_codes.csv`
- `labels.csv`

**3. Run the notebooks** in order. Before running, either:
- Copy the CSV files into the `notebooks/` folder, **or**
- Open each notebook and update the file paths to point to `../data/`

## Author

[@bethel2000](https://github.com/bethel2000)
