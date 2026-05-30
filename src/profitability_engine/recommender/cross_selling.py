"""Task 4: Category Cross-Selling Engine
Identify category pairs frequently purchased together to recommend complementary categories.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder


def build_category_basket_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Build transaction-category basket matrix.
    
    Args:
        df: Transaction DataFrame
        
    Returns:
        One-hot encoded basket matrix
    """
    # Group by transaction to get categories purchased together
    baskets = df.groupby('transaction_id')['category'].apply(list).values
    
    # Convert to one-hot encoded matrix
    te = TransactionEncoder()
    te_ary = te.fit(baskets).transform(baskets)
    basket_df = pd.DataFrame(te_ary, columns=te.columns_)
    
    return basket_df


def find_category_cross_sell_rules(df: pd.DataFrame, 
                                   min_support: float = 0.01,
                                   min_confidence: float = 0.3,
                                   min_lift: float = 1.2) -> pd.DataFrame:
    """Find category pairs with high cross-selling potential.
    
    Args:
        df: Transaction DataFrame
        min_support: Minimum support threshold
        min_confidence: Minimum confidence threshold
        min_lift: Minimum lift threshold
        
    Returns:
        DataFrame with cross-selling rules
    """
    # Build basket matrix
    basket_df = build_category_basket_matrix(df)
    
    # Try multiple support thresholds if no results
    support_candidates = [min_support, 0.005, 0.003, 0.001]
    
    for support in support_candidates:
        try:
            # Find frequent itemsets
            frequent_itemsets = apriori(basket_df, min_support=support, use_colnames=True)
            
            if len(frequent_itemsets) > 0:
                # Generate association rules
                rules = association_rules(frequent_itemsets, 
                                         metric="confidence", 
                                         min_threshold=min_confidence)
                
                if len(rules) > 0:
                    # Filter by lift
                    rules = rules[rules['lift'] >= min_lift]
                    
                    # Sort by lift
                    rules = rules.sort_values('lift', ascending=False)
                    
                    # Clean up the output
                    rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
                    rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))
                    
                    print(f"Found {len(rules)} cross-selling rules with support={support}")
                    return rules
        except Exception as e:
            print(f"Support {support} failed: {e}")
            continue
    
    print("No rules found with any support threshold")
    return pd.DataFrame()


def calculate_category_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate key metrics for each category.
    
    Args:
        df: Transaction DataFrame
        
    Returns:
        DataFrame with category metrics
    """
    metrics = df.groupby('category').agg({
        'total_amount': ['sum', 'mean', 'count'],
        'transaction_id': 'nunique',
        'customer_id': 'nunique'
    }).round(2)
    
    metrics.columns = ['total_revenue', 'avg_transaction_value', 'line_items', 
                       'unique_transactions', 'unique_customers']
    metrics = metrics.sort_values('total_revenue', ascending=False)
    
    return metrics


def generate_cross_sell_recommendations(rules: pd.DataFrame, 
                                        category_metrics: pd.DataFrame,
                                        top_n: int = 10) -> pd.DataFrame:
    """Generate actionable cross-selling recommendations.
    
    Args:
        rules: Association rules DataFrame
        category_metrics: Category performance metrics
        top_n: Number of top recommendations
        
    Returns:
        DataFrame with recommendations
    """
    if len(rules) == 0:
        return pd.DataFrame()
    
    # Select key columns
    recommendations = rules[['antecedents', 'consequents', 'support', 
                            'confidence', 'lift']].head(top_n).copy()
    
    # Add business context
    recommendations['recommendation'] = recommendations.apply(
        lambda row: f"When customer buys {row['antecedents']}, recommend {row['consequents']}", 
        axis=1
    )
    
    # Calculate potential impact
    recommendations['strength'] = recommendations['lift'].apply(
        lambda x: 'Very Strong' if x >= 2.0 else ('Strong' if x >= 1.5 else 'Moderate')
    )
    
    return recommendations


def run_cross_selling_analysis(input_path: str, output_dir: str):
    """Run complete cross-selling analysis.
    
    Args:
        input_path: Path to input CSV
        output_dir: Directory to save outputs
    """
    from ..dataio import load_transactions
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading data...")
    df = load_transactions(input_path)
    
    print("\n=== Category Cross-Selling Analysis ===")
    
    # Calculate category metrics
    print("\n1. Calculating category metrics...")
    category_metrics = calculate_category_metrics(df)
    category_metrics.to_csv(output_dir / "category_metrics.csv")
    print(f"Category metrics saved. Top category: {category_metrics.index[0]} "
          f"with ${category_metrics.iloc[0]['total_revenue']:,.2f} revenue")
    
    # Find cross-selling rules
    print("\n2. Finding cross-selling rules...")
    rules = find_category_cross_sell_rules(df)
    
    if len(rules) > 0:
        # Save all rules
        rules.to_csv(output_dir / "cross_sell_rules_all.csv", index=False)
        
        # Generate top recommendations
        print("\n3. Generating recommendations...")
        recommendations = generate_cross_sell_recommendations(rules, category_metrics)
        recommendations.to_csv(output_dir / "cross_sell_recommendations.csv", index=False)
        
        print(f"\nTop 3 Cross-Selling Opportunities:")
        for idx, row in recommendations.head(3).iterrows():
            print(f"  {idx+1}. {row['antecedents']} → {row['consequents']}")
            print(f"     Lift: {row['lift']:.2f}, Confidence: {row['confidence']:.1%}, "
                  f"Strength: {row['strength']}")
        
        # Calculate business impact
        total_transactions = df['transaction_id'].nunique()
        avg_basket_value = df.groupby('transaction_id')['total_amount'].sum().mean()
        
        print(f"\n=== Business Impact ===")
        print(f"Total transactions analyzed: {total_transactions:,}")
        print(f"Average basket value: ${avg_basket_value:.2f}")
        print(f"Number of actionable cross-sell rules: {len(rules)}")
        
        # Estimate potential revenue increase
        top_rule = rules.iloc[0]
        potential_increase = (top_rule['lift'] - 1) * top_rule['support'] * total_transactions * avg_basket_value
        print(f"Estimated revenue potential from top rule: ${potential_increase:,.2f}")
        
    else:
        print("No cross-selling rules found. Consider adjusting thresholds.")
    
    print(f"\nOutputs saved to {output_dir}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Category Cross-Selling Engine")
    parser.add_argument("--in", dest="input_path", required=True)
    parser.add_argument("--out", dest="output_dir", required=True)
    args = parser.parse_args()
    
    run_cross_selling_analysis(args.input_path, args.output_dir)
