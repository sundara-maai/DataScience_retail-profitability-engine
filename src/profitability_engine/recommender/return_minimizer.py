"""Task 7: Return-Minimizing Recommendations
Analyze return patterns and build a system that down-ranks products with high return rates
for customers showing similar characteristics to frequent returners.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns


def analyze_return_patterns(df: pd.DataFrame) -> tuple:
    """Analyze product and customer return patterns.
    
    Args:
        df: Transaction DataFrame
        
    Returns:
        Tuple of (product_return_rates, customer_return_profiles)
    """
    # Product-level return analysis
    product_returns = df.groupby('product_id').agg({
        'is_returned': ['sum', 'mean', 'count'],
        'category': 'first',
        'subcategory': 'first',
        'brand': 'first',
        'total_amount': 'mean'
    }).reset_index()
    
    product_returns.columns = ['product_id', 'total_returns', 'return_rate', 
                               'total_sales', 'category', 'subcategory', 
                               'brand', 'avg_price']
    product_returns = product_returns[product_returns['total_sales'] >= 5]  # Min 5 sales
    product_returns = product_returns.sort_values('return_rate', ascending=False)
    
    # Customer-level return analysis
    customer_returns = df.groupby('customer_id').agg({
        'is_returned': ['sum', 'mean', 'count'],
        'customer_segment': 'first',
        'age': 'first',
        'gender': 'first',
        'loyalty_member': 'first',
        'total_amount': 'sum'
    }).reset_index()
    
    customer_returns.columns = ['customer_id', 'total_returns', 'return_rate', 
                                'total_purchases', 'segment', 'age', 'gender', 
                                'loyalty_member', 'total_spent']
    customer_returns = customer_returns[customer_returns['total_purchases'] >= 3]  # Min 3 purchases
    customer_returns['is_frequent_returner'] = (customer_returns['return_rate'] > 0.3).astype(int)
    
    return product_returns, customer_returns


def build_return_prediction_features(df: pd.DataFrame, 
                                     product_returns: pd.DataFrame,
                                     customer_returns: pd.DataFrame) -> pd.DataFrame:
    """Build features for return prediction model.
    
    Args:
        df: Transaction DataFrame
        product_returns: Product return rate DataFrame
        customer_returns: Customer return profile DataFrame
        
    Returns:
        DataFrame with features for modeling
    """
    # Start with transaction data
    model_df = df.copy()
    
    # Add product return history
    model_df = model_df.merge(
        product_returns[['product_id', 'return_rate', 'total_returns']].rename(
            columns={'return_rate': 'product_return_rate', 'total_returns': 'product_total_returns'}
        ),
        on='product_id',
        how='left'
    )
    
    # Add customer return history
    model_df = model_df.merge(
        customer_returns[['customer_id', 'return_rate', 'is_frequent_returner']].rename(
            columns={'return_rate': 'customer_return_rate'}
        ),
        on='customer_id',
        how='left'
    )
    
    # Fill missing values
    model_df['product_return_rate'] = model_df['product_return_rate'].fillna(0)
    model_df['product_total_returns'] = model_df['product_total_returns'].fillna(0)
    model_df['customer_return_rate'] = model_df['customer_return_rate'].fillna(0)
    model_df['is_frequent_returner'] = model_df['is_frequent_returner'].fillna(0)
    
    # Create additional features
    model_df['price_category'] = pd.cut(model_df['unit_price'], 
                                        bins=[0, 50, 100, 200, 500, 10000],
                                        labels=['very_low', 'low', 'medium', 'high', 'very_high'])
    
    model_df['discount_category'] = pd.cut(model_df['discount_percentage'],
                                           bins=[-1, 0, 5, 10, 100],
                                           labels=['none', 'low', 'medium', 'high'])
    
    return model_df


def train_return_prediction_model(model_df: pd.DataFrame) -> tuple:
    """Train a model to predict product returns.
    
    Args:
        model_df: DataFrame with features
        
    Returns:
        Tuple of (trained_model, feature_importance, metrics)
    """
    # Select features for modeling
    feature_cols = [
        'product_return_rate', 'customer_return_rate', 'is_frequent_returner',
        'unit_price', 'discount_percentage', 'quantity',
        'age', 'is_weekend', 'is_holiday_season'
    ]
    
    # Encode categorical features
    categorical_features = ['category', 'brand', 'customer_segment', 
                           'payment_method', 'store_location']
    
    for col in categorical_features:
        if col in model_df.columns:
            model_df[f'{col}_encoded'] = model_df[col].astype('category').cat.codes
            feature_cols.append(f'{col}_encoded')
    
    # Prepare data
    X = model_df[feature_cols].fillna(0)
    y = model_df['is_returned'].astype(int)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                         random_state=42, stratify=y)
    
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    print(f"Return rate in training: {y_train.mean():.2%}")
    print(f"Return rate in test: {y_test.mean():.2%}")
    
    # Train model
    print("\nTraining Random Forest model...")
    model = RandomForestClassifier(n_estimators=100, max_depth=10, 
                                   random_state=42, class_weight='balanced',
                                   n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    print("\n=== Model Performance ===")
    print(classification_report(y_test, y_pred, target_names=['Not Returned', 'Returned']))
    
    # Calculate metrics
    metrics = {
        'accuracy': model.score(X_test, y_test),
        'roc_auc': roc_auc_score(y_test, y_pred_proba)
    }
    
    print(f"\nROC AUC Score: {metrics['roc_auc']:.4f}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    return model, feature_importance, metrics, X_test, y_test, y_pred_proba


def generate_return_risk_scores(df: pd.DataFrame, 
                                model,
                                product_returns: pd.DataFrame,
                                customer_returns: pd.DataFrame) -> pd.DataFrame:
    """Generate return risk scores for all customer-product combinations.
    
    Args:
        df: Transaction DataFrame
        model: Trained prediction model
        product_returns: Product return rates
        customer_returns: Customer return profiles
        
    Returns:
        DataFrame with risk scores
    """
    # Build features
    model_df = build_return_prediction_features(df, product_returns, customer_returns)
    
    # Get feature columns (same as training)
    feature_cols = [
        'product_return_rate', 'customer_return_rate', 'is_frequent_returner',
        'unit_price', 'discount_percentage', 'quantity',
        'age', 'is_weekend', 'is_holiday_season'
    ]
    
    categorical_features = ['category', 'brand', 'customer_segment', 
                           'payment_method', 'store_location']
    
    # Encode categorical features (same as training)
    for col in categorical_features:
        if col in model_df.columns:
            model_df[f'{col}_encoded'] = model_df[col].astype('category').cat.codes
            feature_cols.append(f'{col}_encoded')
    
    X = model_df[feature_cols].fillna(0)
    
    # Predict return probability
    return_proba = model.predict_proba(X)[:, 1]
    
    # Add to dataframe
    risk_scores = pd.DataFrame({
        'customer_id': model_df['customer_id'],
        'product_id': model_df['product_id'],
        'category': model_df['category'],
        'subcategory': model_df['subcategory'],
        'return_risk_score': return_proba,
        'actual_returned': model_df['is_returned']
    })
    
    return risk_scores


def create_return_minimizing_recommender(risk_scores: pd.DataFrame,
                                        product_returns: pd.DataFrame,
                                        customer_returns: pd.DataFrame,
                                        risk_threshold: float = 0.3) -> pd.DataFrame:
    """Create recommendations that minimize return risk.
    
    Args:
        risk_scores: DataFrame with return risk scores
        product_returns: Product return rates
        customer_returns: Customer return profiles
        risk_threshold: Threshold above which to down-rank products
        
    Returns:
        DataFrame with recommendations
    """
    # Identify high-risk customer-product pairs
    high_risk = risk_scores[risk_scores['return_risk_score'] > risk_threshold].copy()
    
    # Group by customer to find alternatives
    recommendations = []
    
    for customer_id in high_risk['customer_id'].unique()[:100]:  # Top 100 customers
        customer_high_risk = high_risk[high_risk['customer_id'] == customer_id]
        
        if len(customer_high_risk) > 0:
            # Get categories they're interested in
            interested_categories = customer_high_risk['category'].unique()
            
            # Find low-risk products in same categories
            customer_all_scores = risk_scores[risk_scores['customer_id'] == customer_id]
            
            for category in interested_categories:
                category_scores = customer_all_scores[customer_all_scores['category'] == category]
                
                if len(category_scores) > 0:
                    # Find products with low risk
                    low_risk_products = category_scores[
                        category_scores['return_risk_score'] < 0.2
                    ].sort_values('return_risk_score')
                    
                    if len(low_risk_products) > 0:
                        recommendations.append({
                            'customer_id': customer_id,
                            'category': category,
                            'num_high_risk_products': len(customer_high_risk[
                                customer_high_risk['category'] == category
                            ]),
                            'num_low_risk_alternatives': len(low_risk_products),
                            'recommended_products': low_risk_products['product_id'].head(5).tolist(),
                            'avg_risk_of_alternatives': low_risk_products['return_risk_score'].head(5).mean()
                        })
    
    recommendations_df = pd.DataFrame(recommendations)
    return recommendations_df


def visualize_return_analysis(product_returns: pd.DataFrame,
                              customer_returns: pd.DataFrame,
                              feature_importance: pd.DataFrame,
                              output_dir: Path):
    """Create visualizations for return analysis.
    
    Args:
        product_returns: Product return rates
        customer_returns: Customer return profiles
        feature_importance: Feature importance from model
        output_dir: Directory to save plots
    """
    # 1. Product return rates by category
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    category_returns = product_returns.groupby('category')['return_rate'].mean().sort_values(ascending=False)
    axes[0].bar(range(len(category_returns)), category_returns.values, color='coral')
    axes[0].set_xticks(range(len(category_returns)))
    axes[0].set_xticklabels(category_returns.index, rotation=45, ha='right')
    axes[0].set_ylabel('Average Return Rate')
    axes[0].set_title('Return Rate by Category', fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    
    # 2. Customer return rate distribution
    axes[1].hist(customer_returns['return_rate'], bins=30, color='steelblue', edgecolor='black')
    axes[1].axvline(0.3, color='red', linestyle='--', label='Frequent Returner Threshold')
    axes[1].set_xlabel('Customer Return Rate')
    axes[1].set_ylabel('Number of Customers')
    axes[1].set_title('Distribution of Customer Return Rates', fontweight='bold')
    axes[1].legend()
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "return_patterns.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Feature importance
    plt.figure(figsize=(10, 6))
    top_features = feature_importance.head(10)
    plt.barh(range(len(top_features)), top_features['importance'].values, color='teal')
    plt.yticks(range(len(top_features)), top_features['feature'].values)
    plt.xlabel('Importance')
    plt.title('Top 10 Features for Return Prediction', fontweight='bold', fontsize=14)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png", dpi=150, bbox_inches='tight')
    plt.close()


def run_return_minimizing_analysis(input_path: str, output_dir: str):
    """Run complete return-minimizing recommendation analysis.
    
    Args:
        input_path: Path to input CSV
        output_dir: Directory to save outputs
    """
    from ..dataio import load_transactions
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading data...")
    df = load_transactions(input_path)
    
    print("\n=== Return-Minimizing Recommendations ===")
    
    # Analyze return patterns
    print("\n1. Analyzing return patterns...")
    product_returns, customer_returns = analyze_return_patterns(df)
    
    product_returns.to_csv(output_dir / "product_return_rates.csv", index=False)
    customer_returns.to_csv(output_dir / "customer_return_profiles.csv", index=False)
    
    print(f"Products analyzed: {len(product_returns)}")
    print(f"Customers analyzed: {len(customer_returns)}")
    print(f"Overall return rate: {df['is_returned'].mean():.2%}")
    print(f"Frequent returners (>30% rate): {customer_returns['is_frequent_returner'].sum()}")
    
    # Build features and train model
    print("\n2. Building prediction model...")
    model_df = build_return_prediction_features(df, product_returns, customer_returns)
    model, feature_importance, metrics, X_test, y_test, y_pred_proba = train_return_prediction_model(model_df)
    
    feature_importance.to_csv(output_dir / "feature_importance.csv", index=False)
    
    # Generate risk scores
    print("\n3. Generating return risk scores...")
    risk_scores = generate_return_risk_scores(df, model, product_returns, customer_returns)
    risk_scores.to_csv(output_dir / "return_risk_scores.csv", index=False)
    
    # Create recommendations
    print("\n4. Creating return-minimizing recommendations...")
    recommendations = create_return_minimizing_recommender(risk_scores, product_returns, 
                                                          customer_returns, risk_threshold=0.3)
    
    if len(recommendations) > 0:
        recommendations.to_csv(output_dir / "return_minimizing_recommendations.csv", index=False)
        
        print(f"\nGenerated recommendations for {len(recommendations)} customer-category pairs")
        print(f"\nSample recommendations:")
        for idx, row in recommendations.head(3).iterrows():
            print(f"  Customer {row['customer_id']} - {row['category']}:")
            print(f"    High-risk products to avoid: {row['num_high_risk_products']}")
            print(f"    Low-risk alternatives found: {row['num_low_risk_alternatives']}")
            print(f"    Average risk of alternatives: {row['avg_risk_of_alternatives']:.2%}")
    
    # Create visualizations
    print("\n5. Creating visualizations...")
    visualize_return_analysis(product_returns, customer_returns, feature_importance, output_dir)
    
    # Calculate business impact
    print("\n=== Business Impact ===")
    total_returns = df['is_returned'].sum()
    total_return_value = df[df['is_returned'] == True]['total_amount'].sum()
    avg_return_value = total_return_value / total_returns if total_returns > 0 else 0
    
    print(f"Total returns: {total_returns:,}")
    print(f"Total return value: ${total_return_value:,.2f}")
    print(f"Average return value: ${avg_return_value:.2f}")
    print(f"Model ROC AUC: {metrics['roc_auc']:.4f}")
    
    # Estimate savings from 10% reduction in returns
    estimated_savings = total_return_value * 0.10
    print(f"\nEstimated savings from 10% return reduction: ${estimated_savings:,.2f}")
    
    print(f"\nOutputs saved to {output_dir}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Return-Minimizing Recommendations")
    parser.add_argument("--in", dest="input_path", required=True)
    parser.add_argument("--out", dest="output_dir", required=True)
    args = parser.parse_args()
    
    run_return_minimizing_analysis(args.input_path, args.output_dir)
