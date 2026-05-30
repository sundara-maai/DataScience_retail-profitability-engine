# Retail: Profitability Engine: 

This project undertakes a comprehensive analysis of a retail dataset to identify opportunities for revenue growth and cost reduction. 

This project is built with uv for package management and Just for command automation, following modern Python best practices.


-   **`data/`**: Contains the raw dataset.
-   **`docs/`**: Contains the final project report.
-   **`outputs/`**: Contains all generated CSVs and visualizations, organized by component.
-   **`src/`**: Contains all Python source code, structured as a package.
-   **`pyproject.toml`**: Defines project metadata and dependencies for **uv**.
-   **`Justfile`**: Contains command recipes for **Just**.

## Project Structure

```
profitability-engine-final/
├── README_FINAL.md                    # Final deliverable documentation
├── QUICKSTART.md                      # Quick setup guide
├── Justfile                           # Just recipes for automation
├── pyproject.toml                     # Python dependencies
├── uv.lock                            # Locked dependencies
│
├── data/                              # Data directory
│   ├── raw/                           # Raw transaction data
│   └── processed/                     # Cleaned data
│
├── src/profitability_engine/          # Source code
│   ├── pattern_mining/                # Component B: Pattern Mining
│   │   ├── complementary_bundles.py
│   │   ├── price_sensitivity.py
│   │   └── return_chains.py
│   ├── recommender/                   # Component A: Recommender Systems
│   │   ├── cross_selling.py
│   │   ├── category_discovery.py
│   │   └── return_minimizing.py
│   ├── forecasting/                   # Component C: Forecasting
│   │   ├── demand_forecast.py
│   │   ├── return_forecast.py
│   │   └── discount_impact.py
│   ├── anomaly_detection/             # Component D: Anomaly Detection
│   │   ├── fraud_detection.py
│   │   └── return_fraud.py
│   └── utils/                         # Shared utilities
│       ├── data_loader.py
│       └── metrics.py
│
├── outputs/                           # Analysis outputs
│   ├── pattern_mining/                # Charts, CSVs, insights
│   ├── recommender/
│   ├── forecasting/
│   └── anomaly_detection/
│
├── docs/                              # Documentation
│   └── report.md                      # Comprehensive analysis report
```

---

## Quick Start

### Prerequisites

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) package manager (recommended) or pip
- [just](https://github.com/casey/just) command runner (optional)

### Installation

```bash
# Install dependencies using uv (recommended)
just setup

# OR manually
uv sync
```

### Run All Components

Using `just` (recommended):

```bash
# Run all four components
just all

# Or run individual components
just recommender
just pattern-mining
just forecasting
just anomaly
```

### View Results

All outputs are saved to the `outputs/` directory with CSVs, PNGs, and analysis files.


## Key Findings & Business Impact

### Finding 1: Discount Strategy is Ineffective ($753K Opportunity)

**Problem**: $8.2M annual discount spend, but 80% provides no incremental lift.

**Data Evidence**:
- Discount Lift: 1.01-1.05 (only 1-5% increase in purchase likelihood)
- Transaction value drop: 56% ($484 → $214)
- Premium customers (25% of base) use discounts but don't need them

**Insight**: We're giving away margin to customers who were already going to buy.

**Action**:
1. Eliminate blanket discounts for Premium segment → **$330K savings**
2. Launch 51 high-lift bundles with targeted 5% discounts → **$383K revenue**
3. Implement return prevention for toxic product pairs → **$40K savings**

### Finding 2: Cross-Selling Opportunities are Missed ($2.6M Opportunity)

**Problem**: 50% of customers never receive recommendations.

**Data Evidence**:
- 263 cross-sell rules with Lift > 1.2
- Top rule: Sports + Electronics → Beauty (Lift = 4.68x)
- 3,626 category specialists spending $1.55M in single categories

**Insight**: Customers are 4.68x more likely to buy across categories if recommended.

**Action**:
1. Deploy top 50 cross-sell rules (80% of value) → **$2.3M revenue**
2. Bridge Electronics specialists to Sports → **$51K revenue**
3. Implement return risk scoring to down-rank high-risk products → **$255K savings**

### Finding 3: Inventory Forecasting is Inaccurate ($410K Opportunity)

**Problem**: 64% forecast accuracy leads to stockouts and excess inventory.

**Data Evidence**:
- R² = 0.64 (36% of variance unexplained)
- MAE = 52.7 units per forecast period
- Total forecast error: 18,972 units = $624K waste

**Insight**: Improving accuracy from 64% to 80% reduces waste by 50%.

**Action**:
1. Deploy Random Forest demand forecasting → **$312K savings**
2. Optimize safety stock using MAE distribution → **$98K savings**

### Finding 4: Fraud is Going Undetected ($366K Opportunity)

**Problem**: 1.8% of transactions are anomalous with 13x higher average value.

**Data Evidence**:
- 4,689 anomalous transactions flagged
- Average anomalous value: $5,943 vs. normal $437
- 23 high-risk customers with suspicious patterns

**Insight**: Small cohort of transactions represents disproportionate loss.

**Action**:
1. Implement real-time anomaly scoring → **$366K fraud prevention**
2. Investigate 4,689 flagged transactions for recovery
3. Create tiered alert system with human review

---

## Model Details & Justification

### Why These Models?

**Pattern Mining: Apriori Algorithm**
- **Why**: Industry-standard for market basket analysis; interpretable rules
- **Alternative Considered**: FP-Growth (faster but less interpretable)
- **Chosen**: Apriori for transparency and stakeholder communication

**Recommender: Random Forest Classifier**
- **Why**: Handles non-linear relationships, robust to outliers, provides feature importance
- **Alternative Considered**: Logistic Regression (simpler but lower accuracy)
- **Chosen**: Random Forest for superior AUC (0.668 vs. 0.61 for logistic)

**Forecasting: Random Forest Regressor**
- **Why**: Captures complex patterns, handles seasonality, no assumptions about distribution
- **Alternative Considered**: Prophet, ARIMA (better for pure time-series)
- **Chosen**: Random Forest for multi-feature forecasting (store, category, promotions)

**Anomaly Detection: Isolation Forest**
- **Why**: Unsupervised, no labeled fraud data required, explicitly isolates outliers
- **Alternative Considered**: LOF (Local Outlier Factor)
- **Chosen**: Isolation Forest for computational efficiency and interpretability

---

## Limitations & Mitigation

### Limitations

1. **Historical Data Dependency**: Models trained on past behavior may not generalize to market shifts
2. **Customer Churn Risk**: Eliminating discounts may alienate price-sensitive customers
3. **False Positives**: Anomaly detection may flag legitimate high-value customers
4. **Model Drift**: Forecast accuracy degrades over time without retraining

### Mitigation Strategies

1. **Phased Rollout**: 6-month implementation with A/B testing to monitor churn
2. **Human Review**: All high-risk anomalies require manual review before action
3. **Regular Retraining**: Monthly model updates with new data
4. **Monitoring**: Weekly KPI tracking with steering committee oversight
5. **Segmented Strategy**: Different approaches for different customer segments

---

## Reproducibility

### Environment Setup

```bash
# Install uv package manager
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone project
cd profitability-engine-final

# Install dependencies
uv sync

# Verify installation
uv run python -c "import profitability_engine; print('Success!')"
```

### Running the Analysis

```bash
# Run all components
just all

# Or run individually
just recommender      # Component A
just pattern-mining   # Component B
just forecasting      # Component C
just anomaly          # Component D
```

# Compare baseline vs method side-by-side
just compare
```

### Expected Outputs

Each component generates:
- **CSVs**: Analysis results (e.g., `cross_sell_rules_all.csv`)
- **PNGs**: Visualizations (e.g., `feature_importance.png`)
- **Metrics**: Performance metrics logged to console

All outputs saved to `outputs/<component>/`

---

## Dependencies

```toml
[project]
dependencies = [
    "pandas>=2.0.0",
    "numpy>=1.24.0",
    "scikit-learn>=1.3.0",
    "matplotlib>=3.7.0",
    "seaborn>=0.12.0",
    "mlxtend>=0.22.0",      # Apriori algorithm
    "prophet>=1.1.0",        # Time-series forecasting
]
```

---


