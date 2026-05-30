"""Unified Anomaly Detection Suite
Task 1: Anomalous Transaction Amount Detection
Task 4: Return Fraud Networks
Task 9: Supervised Fraud Classification
"""
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_curve
import warnings
warnings.filterwarnings('ignore')


# TASK 1: ANOMALOUS TRANSACTION AMOUNT DETECTION


def detect_anomalous_transactions(df: pd.DataFrame, output_dir: Path):
    """Detect transactions with anomalous amounts using Isolation Forest.
    
    Args:
        df: Transaction DataFrame
        output_dir: Directory to save outputs
    """
    print("\n=== Task 1: Anomalous Transaction Amount Detection ===")
    
    # Prepare features
    transaction_features = df.groupby('transaction_id').agg({
        'total_amount': 'sum',
        'quantity': 'sum',
        'product_id': 'nunique',
        'discount_percentage': 'mean',
        'unit_price': 'mean'
    }).reset_index()
    
    transaction_features.columns = ['transaction_id', 'total_amount', 'total_quantity',
                                    'num_products', 'avg_discount', 'avg_price']
    
    # Add customer info
    customer_info = df.groupby('transaction_id').agg({
        'customer_id': 'first',
        'customer_segment': 'first',
        'payment_method': 'first',
        'store_location': 'first'
    }).reset_index()
    
    transaction_features = transaction_features.merge(customer_info, on='transaction_id')
    
    # Features for anomaly detection
    feature_cols = ['total_amount', 'total_quantity', 'num_products', 'avg_discount', 'avg_price']
    X = transaction_features[feature_cols].fillna(0)
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train Isolation Forest
    print("Training Isolation Forest model...")
    iso_forest = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
    predictions = iso_forest.fit_predict(X_scaled)
    
    # Add predictions
    transaction_features['is_anomaly'] = (predictions == -1).astype(int)
    transaction_features['anomaly_score'] = iso_forest.score_samples(X_scaled)
    
    # Analyze anomalies
    num_anomalies = transaction_features['is_anomaly'].sum()
    anomaly_rate = num_anomalies / len(transaction_features) * 100
    
    print(f"\nDetected {num_anomalies} anomalous transactions ({anomaly_rate:.2f}%)")
    
    # Get top anomalies
    top_anomalies = transaction_features[transaction_features['is_anomaly'] == 1].sort_values(
        'anomaly_score'
    ).head(100)
    
    top_anomalies.to_csv(output_dir / "anomalous_transactions.csv", index=False)
    
    # Analyze characteristics
    print(f"\nAnomalous Transaction Characteristics:")
    print(f"  Average amount: ${top_anomalies['total_amount'].mean():,.2f}")
    print(f"  Average quantity: {top_anomalies['total_quantity'].mean():.1f}")
    print(f"  Average products: {top_anomalies['num_products'].mean():.1f}")
    
    # Compare to normal transactions
    normal_trans = transaction_features[transaction_features['is_anomaly'] == 0]
    print(f"\nNormal Transaction Characteristics:")
    print(f"  Average amount: ${normal_trans['total_amount'].mean():,.2f}")
    print(f"  Average quantity: {normal_trans['total_quantity'].mean():.1f}")
    print(f"  Average products: {normal_trans['num_products'].mean():.1f}")
    
    # Business impact
    anomalous_value = top_anomalies['total_amount'].sum()
    
    print(f"\n=== Business Impact ===")
    print(f"Total value of anomalous transactions: ${anomalous_value:,.2f}")
    print(f"Potential fraud/error value (assuming 30% are fraudulent): ${anomalous_value * 0.30:,.2f}")
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Amount distribution
    axes[0].hist(normal_trans['total_amount'], bins=50, alpha=0.7, label='Normal', color='blue')
    axes[0].hist(top_anomalies['total_amount'], bins=50, alpha=0.7, label='Anomalous', color='red')
    axes[0].set_xlabel('Transaction Amount ($)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Transaction Amount Distribution', fontweight='bold')
    axes[0].legend()
    axes[0].set_xlim(0, 5000)
    
    # Plot 2: Anomaly score distribution
    axes[1].hist(transaction_features['anomaly_score'], bins=50, color='teal', edgecolor='black')
    axes[1].axvline(transaction_features[transaction_features['is_anomaly'] == 1]['anomaly_score'].max(),
                   color='red', linestyle='--', label='Anomaly Threshold')
    axes[1].set_xlabel('Anomaly Score')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Anomaly Score Distribution', fontweight='bold')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / "anomalous_transactions.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    return transaction_features, iso_forest



# TASK 4: RETURN FRAUD NETWORKS


def detect_return_fraud_networks(df: pd.DataFrame, output_dir: Path):
    """Detect organized fraud rings exploiting return policies.
    
    Args:
        df: Transaction DataFrame
        output_dir: Directory to save outputs
    """
    print("\n=== Task 4: Return Fraud Networks ===")
    
    # Filter to returned items
    returns_df = df[df['is_returned'] == True].copy()
    
    print(f"Analyzing {len(returns_df)} returned items")
    
    # Analyze return patterns by customer
    customer_returns = returns_df.groupby('customer_id').agg({
        'transaction_id': 'nunique',
        'total_amount': 'sum',
        'product_id': 'nunique',
        'is_returned': 'count',
        'customer_segment': 'first'
    }).reset_index()
    
    customer_returns.columns = ['customer_id', 'num_return_transactions', 'total_return_value',
                                'num_products_returned', 'num_items_returned', 'segment']
    
    # Calculate return rate
    customer_totals = df.groupby('customer_id').agg({
        'transaction_id': 'nunique',
        'total_amount': 'sum'
    }).reset_index()
    customer_totals.columns = ['customer_id', 'total_transactions', 'total_spent']
    
    customer_returns = customer_returns.merge(customer_totals, on='customer_id')
    customer_returns['return_rate'] = (customer_returns['num_return_transactions'] / 
                                       customer_returns['total_transactions'])
    customer_returns['return_value_rate'] = (customer_returns['total_return_value'] / 
                                             customer_returns['total_spent'])
    
    # Identify suspicious patterns
    # Flag 1: High return rate (>50%)
    # Flag 2: High return value (>$1000)
    # Flag 3: Many products returned (>10)
    
    customer_returns['flag_high_return_rate'] = (customer_returns['return_rate'] > 0.5).astype(int)
    customer_returns['flag_high_return_value'] = (customer_returns['total_return_value'] > 1000).astype(int)
    customer_returns['flag_many_products'] = (customer_returns['num_products_returned'] > 10).astype(int)
    
    customer_returns['fraud_risk_score'] = (customer_returns['flag_high_return_rate'] +
                                            customer_returns['flag_high_return_value'] +
                                            customer_returns['flag_many_products'])
    
    # Identify high-risk customers
    high_risk = customer_returns[customer_returns['fraud_risk_score'] >= 2].sort_values(
        'total_return_value', ascending=False
    )
    
    print(f"\nIdentified {len(high_risk)} high-risk customers")
    
    high_risk.to_csv(output_dir / "return_fraud_suspects.csv", index=False)
    
    # Analyze networks (customers who return similar products)
    # Group by product to find customers returning the same items
    product_returners = returns_df.groupby('product_id')['customer_id'].apply(list).reset_index()
    product_returners['num_returners'] = product_returners['customer_id'].apply(len)
    
    # Find products with multiple returners (potential organized fraud)
    multi_returner_products = product_returners[product_returners['num_returners'] >= 3]
    
    print(f"Found {len(multi_returner_products)} products with 3+ different returners")
    
    # Calculate business impact
    high_risk_value = high_risk['total_return_value'].sum()
    
    print(f"\n=== Business Impact ===")
    print(f"Total return value from high-risk customers: ${high_risk_value:,.2f}")
    print(f"Estimated fraud loss (assuming 50% are fraudulent): ${high_risk_value * 0.50:,.2f}")
    print(f"Potential savings from fraud prevention: ${high_risk_value * 0.50 * 0.80:,.2f}")
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Fraud risk score distribution
    risk_counts = customer_returns['fraud_risk_score'].value_counts().sort_index()
    axes[0].bar(risk_counts.index, risk_counts.values, color=['green', 'yellow', 'orange', 'red'])
    axes[0].set_xlabel('Fraud Risk Score')
    axes[0].set_ylabel('Number of Customers')
    axes[0].set_title('Return Fraud Risk Distribution', fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Plot 2: Return rate vs return value for high-risk customers
    if len(high_risk) > 0:
        axes[1].scatter(high_risk['return_rate'], high_risk['total_return_value'], 
                       c=high_risk['fraud_risk_score'], cmap='Reds', s=100, alpha=0.6)
        axes[1].set_xlabel('Return Rate')
        axes[1].set_ylabel('Total Return Value ($)')
        axes[1].set_title('High-Risk Customer Profile', fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        cbar = plt.colorbar(axes[1].collections[0], ax=axes[1])
        cbar.set_label('Risk Score')
    
    plt.tight_layout()
    plt.savefig(output_dir / "return_fraud_networks.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    return customer_returns, high_risk



# TASK 9: SUPERVISED FRAUD CLASSIFICATION


def train_fraud_classifier(df: pd.DataFrame, output_dir: Path):
    """Train a supervised model to classify fraudulent transactions.
    
    Args:
        df: Transaction DataFrame
        output_dir: Directory to save outputs
    """
    print("\n=== Task 9: Supervised Fraud Classification ===")
    
    # Prepare features
    feature_data = df.copy()
    
    # Encode categorical variables
    feature_data['payment_method_encoded'] = feature_data['payment_method'].astype('category').cat.codes
    feature_data['store_location_encoded'] = feature_data['store_location'].astype('category').cat.codes
    feature_data['category_encoded'] = feature_data['category'].astype('category').cat.codes
    feature_data['customer_segment_encoded'] = feature_data['customer_segment'].astype('category').cat.codes
    
    # Select features
    feature_cols = [
        'total_amount', 'quantity', 'unit_price', 'discount_percentage',
        'age', 'is_weekend', 'is_holiday_season', 'hour',
        'payment_method_encoded', 'store_location_encoded', 
        'category_encoded', 'customer_segment_encoded'
    ]
    
    X = feature_data[feature_cols].fillna(0)
    y = feature_data['is_fraud'].astype(int)
    
    # Check class distribution
    fraud_count = y.sum()
    fraud_rate = fraud_count / len(y) * 100
    
    print(f"Total transactions: {len(y):,}")
    print(f"Fraudulent transactions: {fraud_count} ({fraud_rate:.2f}%)")
    
    if fraud_count < 10:
        print("Insufficient fraud samples for training. Skipping supervised classification.")
        return None, None
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                         random_state=42, stratify=y)
    
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # Train model
    print("Training Random Forest fraud classifier...")
    model = RandomForestClassifier(n_estimators=100, max_depth=10, 
                                   class_weight='balanced', random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Evaluate
    print("\n=== Model Performance ===")
    print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Fraud']))
    
    # Calculate ROC AUC
    if len(np.unique(y_test)) > 1:
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        print(f"ROC AUC Score: {roc_auc:.4f}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    feature_importance.to_csv(output_dir / "fraud_feature_importance.csv", index=False)
    
    print(f"\nTop 5 Features for Fraud Detection:")
    for idx, row in feature_importance.head(5).iterrows():
        print(f"  {row['feature']}: {row['importance']:.4f}")
    
    # Generate fraud risk scores for all transactions
    fraud_scores = pd.DataFrame({
        'transaction_id': feature_data['transaction_id'],
        'customer_id': feature_data['customer_id'],
        'total_amount': feature_data['total_amount'],
        'actual_fraud': feature_data['is_fraud'],
        'fraud_probability': model.predict_proba(X)[:, 1]
    })
    
    fraud_scores = fraud_scores.sort_values('fraud_probability', ascending=False)
    fraud_scores.head(1000).to_csv(output_dir / "high_fraud_risk_transactions.csv", index=False)
    
    # Business impact
    high_risk_threshold = 0.5
    high_risk_trans = fraud_scores[fraud_scores['fraud_probability'] > high_risk_threshold]
    high_risk_value = high_risk_trans['total_amount'].sum()
    
    print(f"\n=== Business Impact ===")
    print(f"Transactions flagged as high fraud risk: {len(high_risk_trans):,}")
    print(f"Total value at risk: ${high_risk_value:,.2f}")
    print(f"Potential savings from fraud prevention (80% success): ${high_risk_value * 0.80:,.2f}")
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Feature importance
    top_features = feature_importance.head(10)
    axes[0].barh(range(len(top_features)), top_features['importance'].values, color='teal')
    axes[0].set_yticks(range(len(top_features)))
    axes[0].set_yticklabels(top_features['feature'].values, fontsize=9)
    axes[0].set_xlabel('Importance')
    axes[0].set_title('Top 10 Features for Fraud Detection', fontweight='bold')
    axes[0].invert_yaxis()
    axes[0].grid(axis='x', alpha=0.3)
    
    # Plot 2: Fraud probability distribution
    axes[1].hist(fraud_scores[fraud_scores['actual_fraud'] == 0]['fraud_probability'], 
                bins=50, alpha=0.7, label='Legitimate', color='blue')
    axes[1].hist(fraud_scores[fraud_scores['actual_fraud'] == 1]['fraud_probability'], 
                bins=50, alpha=0.7, label='Fraud', color='red')
    axes[1].set_xlabel('Fraud Probability')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Fraud Probability Distribution', fontweight='bold')
    axes[1].legend()
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "fraud_classification.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    return model, fraud_scores


def run_anomaly_detection_suite(input_path: str, output_dir: str):
    """Run all anomaly detection tasks.
    
    Args:
        input_path: Path to input CSV
        output_dir: Directory to save outputs
    """
    from ..dataio import load_transactions
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading data...")
    df = load_transactions(input_path)
    
    print("\n" + "="*70)
    print("ANOMALY DETECTION SUITE: Protect the Ecosystem")
    print("="*70)
    
    # Task 1: Anomalous Transaction Detection
    transaction_features, iso_forest = detect_anomalous_transactions(df, output_dir)
    
    # Task 4: Return Fraud Networks
    customer_returns, high_risk = detect_return_fraud_networks(df, output_dir)
    
    # Task 9: Supervised Fraud Classification
    fraud_model, fraud_scores = train_fraud_classifier(df, output_dir)
    
    # Summary
    print("\n" + "="*70)
    print("ANOMALY DETECTION SUITE COMPLETE")
    print("="*70)
    print(f"\nAll outputs saved to {output_dir}")
    print("\nKey Deliverables:")
    print("  - Anomalous transaction detection using Isolation Forest")
    print("  - Return fraud network identification")
    print("  - Supervised fraud classification model")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Anomaly Detection Suite")
    parser.add_argument("--in", dest="input_path", required=True)
    parser.add_argument("--out", dest="output_dir", required=True)
    args = parser.parse_args()
    
    run_anomaly_detection_suite(args.input_path, args.output_dir)
