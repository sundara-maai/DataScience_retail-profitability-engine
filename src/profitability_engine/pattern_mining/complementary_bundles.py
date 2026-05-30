"""Task 13: Complementary Bundles
Find high-lift product combinations that can be bundled with discounts to increase profit margin.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder


def find_subcategory_bundles(df: pd.DataFrame, 
                             min_support: float = 0.01,
                             min_lift: float = 1.5) -> pd.DataFrame:
    """Find high-lift subcategory bundles.
    
    Args:
        df: Transaction DataFrame
        min_support: Minimum support threshold
        min_lift: Minimum lift threshold
        
    Returns:
        DataFrame with bundle rules
    """
    # Group by transaction to get subcategories purchased together
    baskets = df.groupby('transaction_id')['subcategory'].apply(list).values
    
    # Convert to one-hot encoded matrix
    te = TransactionEncoder()
    te_ary = te.fit(baskets).transform(baskets)
    basket_df = pd.DataFrame(te_ary, columns=te.columns_)
    
    # Try multiple support thresholds
    support_candidates = [min_support, 0.005, 0.003, 0.001]
    
    for support in support_candidates:
        try:
            # Find frequent itemsets
            frequent_itemsets = apriori(basket_df, min_support=support, 
                                       use_colnames=True, max_len=2)
            
            if len(frequent_itemsets) > 0:
                # Generate association rules
                rules = association_rules(frequent_itemsets, metric="lift", 
                                         min_threshold=min_lift)
                
                if len(rules) > 0:
                    # Clean up
                    rules['subcategory_1'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
                    rules['subcategory_2'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))
                    
                    # Add category information
                    subcat_to_cat = df[['subcategory', 'category']].drop_duplicates()
                    
                    rules = rules.merge(
                        subcat_to_cat.rename(columns={'subcategory': 'subcategory_1', 
                                                     'category': 'category_1'}),
                        on='subcategory_1', how='left'
                    )
                    
                    rules = rules.sort_values('lift', ascending=False)
                    
                    print(f"Found {len(rules)} bundle rules with support={support}")
                    return rules
        except Exception as e:
            print(f"Support {support} failed: {e}")
            continue
    
    print("No bundle rules found")
    return pd.DataFrame()


def calculate_bundle_profitability(df: pd.DataFrame, rules: pd.DataFrame) -> pd.DataFrame:
    """Calculate profitability metrics for each bundle.
    
    Args:
        df: Transaction DataFrame
        rules: Bundle rules DataFrame
        
    Returns:
        DataFrame with profitability analysis
    """
    if len(rules) == 0:
        return pd.DataFrame()
    
    profitability = []
    
    for idx, rule in rules.head(50).iterrows():  # Top 50 bundles
        subcat_1 = rule['subcategory_1']
        subcat_2 = rule['subcategory_2']
        
        # Get transactions with both subcategories
        transactions_with_both = df.groupby('transaction_id')['subcategory'].apply(set)
        
        # Split subcategories if they're comma-separated
        subcat_1_set = set(subcat_1.split(', '))
        subcat_2_set = set(subcat_2.split(', '))
        
        matching_transactions = transactions_with_both[
            transactions_with_both.apply(lambda x: subcat_1_set.issubset(x) and subcat_2_set.issubset(x))
        ].index
        
        if len(matching_transactions) > 0:
            bundle_data = df[df['transaction_id'].isin(matching_transactions)]
            
            # Calculate metrics
            avg_basket_value = bundle_data.groupby('transaction_id')['total_amount'].sum().mean()
            total_revenue = bundle_data.groupby('transaction_id')['total_amount'].sum().sum()
            num_transactions = len(matching_transactions)
            
            # Estimate profit (40% margin)
            estimated_profit = total_revenue * 0.40
            
            profitability.append({
                'bundle': f"{subcat_1} + {subcat_2}",
                'subcategory_1': subcat_1,
                'subcategory_2': subcat_2,
                'lift': rule['lift'],
                'support': rule['support'],
                'confidence': rule['confidence'],
                'num_transactions': num_transactions,
                'avg_basket_value': avg_basket_value,
                'total_revenue': total_revenue,
                'estimated_profit': estimated_profit,
                'profit_per_transaction': estimated_profit / num_transactions if num_transactions > 0 else 0
            })
    
    profitability_df = pd.DataFrame(profitability)
    profitability_df = profitability_df.sort_values('estimated_profit', ascending=False)
    
    return profitability_df


def recommend_bundle_discounts(profitability_df: pd.DataFrame, 
                               discount_range: tuple = (5, 15)) -> pd.DataFrame:
    """Recommend optimal bundle discounts to maximize profit.
    
    Args:
        profitability_df: Bundle profitability DataFrame
        discount_range: Min and max discount percentages
        
    Returns:
        DataFrame with bundle discount recommendations
    """
    if len(profitability_df) == 0:
        return pd.DataFrame()
    
    recommendations = []
    
    for idx, bundle in profitability_df.head(20).iterrows():
        # Calculate optimal discount
        # Higher lift = stronger natural affinity = less discount needed
        if bundle['lift'] >= 3.0:
            recommended_discount = discount_range[0]  # 5%
        elif bundle['lift'] >= 2.0:
            recommended_discount = (discount_range[0] + discount_range[1]) / 2  # 10%
        else:
            recommended_discount = discount_range[1]  # 15%
        
        # Calculate expected impact
        current_profit = bundle['estimated_profit']
        
        # Assume discount increases volume by 20% but reduces margin
        new_volume_multiplier = 1.20
        margin_after_discount = 0.40 - (recommended_discount / 100)
        
        projected_profit = (bundle['total_revenue'] * new_volume_multiplier * 
                           margin_after_discount)
        
        profit_increase = projected_profit - current_profit
        
        recommendations.append({
            'bundle': bundle['bundle'],
            'current_lift': bundle['lift'],
            'current_transactions': bundle['num_transactions'],
            'current_profit': current_profit,
            'recommended_discount': recommended_discount,
            'projected_profit': projected_profit,
            'profit_increase': profit_increase,
            'roi': (profit_increase / current_profit * 100) if current_profit > 0 else 0
        })
    
    recommendations_df = pd.DataFrame(recommendations)
    recommendations_df = recommendations_df.sort_values('profit_increase', ascending=False)
    
    return recommendations_df


def find_cross_category_bundles(df: pd.DataFrame) -> pd.DataFrame:
    """Find bundles that span multiple categories.
    
    Args:
        df: Transaction DataFrame
        
    Returns:
        DataFrame with cross-category bundles
    """
    # Group by transaction
    transaction_categories = df.groupby('transaction_id')['category'].apply(list).values
    
    # Filter to transactions with multiple categories
    multi_category_baskets = [basket for basket in transaction_categories if len(set(basket)) >= 2]
    
    if len(multi_category_baskets) < 10:
        return pd.DataFrame()
    
    # Convert to one-hot encoded matrix
    te = TransactionEncoder()
    te_ary = te.fit(multi_category_baskets).transform(multi_category_baskets)
    basket_df = pd.DataFrame(te_ary, columns=te.columns_)
    
    # Find frequent itemsets
    try:
        frequent_itemsets = apriori(basket_df, min_support=0.01, use_colnames=True, max_len=2)
        
        if len(frequent_itemsets) > 0:
            # Generate association rules
            rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.2)
            
            if len(rules) > 0:
                rules['category_1'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
                rules['category_2'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))
                
                rules = rules[['category_1', 'category_2', 'support', 'confidence', 'lift']]
                rules = rules.sort_values('lift', ascending=False)
                
                return rules
    except:
        pass
    
    return pd.DataFrame()


def visualize_bundles(profitability_df: pd.DataFrame,
                     recommendations_df: pd.DataFrame,
                     output_dir: Path):
    """Create visualizations for bundle analysis.
    
    Args:
        profitability_df: Bundle profitability DataFrame
        recommendations_df: Bundle recommendations DataFrame
        output_dir: Directory to save plots
    """
    if len(profitability_df) == 0:
        return
    
    # 1. Top bundles by profit
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    top_bundles = profitability_df.head(10)
    bundle_labels = [b[:30] + '...' if len(b) > 30 else b for b in top_bundles['bundle'].values]
    
    axes[0].barh(range(len(top_bundles)), top_bundles['estimated_profit'].values, color='teal')
    axes[0].set_yticks(range(len(top_bundles)))
    axes[0].set_yticklabels(bundle_labels, fontsize=8)
    axes[0].set_xlabel('Estimated Profit ($)')
    axes[0].set_title('Top 10 Most Profitable Bundles', fontweight='bold')
    axes[0].invert_yaxis()
    axes[0].grid(axis='x', alpha=0.3)
    
    # 2. Lift vs Profit scatter
    axes[1].scatter(profitability_df['lift'], profitability_df['estimated_profit'], 
                   alpha=0.6, s=100, c='coral')
    axes[1].set_xlabel('Lift')
    axes[1].set_ylabel('Estimated Profit ($)')
    axes[1].set_title('Bundle Lift vs Profitability', fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "bundle_profitability.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Recommended discounts
    if len(recommendations_df) > 0:
        plt.figure(figsize=(10, 6))
        
        top_recs = recommendations_df.head(10)
        rec_labels = [b[:30] + '...' if len(b) > 30 else b for b in top_recs['bundle'].values]
        
        plt.barh(range(len(top_recs)), top_recs['profit_increase'].values, color='green')
        plt.yticks(range(len(top_recs)), rec_labels, fontsize=8)
        plt.xlabel('Projected Profit Increase ($)')
        plt.title('Top 10 Bundle Discount Opportunities', fontweight='bold', fontsize=14)
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / "bundle_recommendations.png", dpi=150, bbox_inches='tight')
        plt.close()


def run_complementary_bundle_analysis(input_path: str, output_dir: str):
    """Run complete complementary bundle analysis.
    
    Args:
        input_path: Path to input CSV
        output_dir: Directory to save outputs
    """
    from ..dataio import load_transactions
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading data...")
    df = load_transactions(input_path)
    
    print("\n=== Complementary Bundle Analysis ===")
    
    # 1. Find subcategory bundles
    print("\n1. Finding high-lift subcategory bundles...")
    rules = find_subcategory_bundles(df, min_support=0.01, min_lift=1.5)
    
    if len(rules) > 0:
        rules.to_csv(output_dir / "subcategory_bundles.csv", index=False)
        
        print(f"\nTop 5 Bundles by Lift:")
        for idx, row in rules.head(5).iterrows():
            print(f"  {row['subcategory_1']} + {row['subcategory_2']}")
            print(f"    Lift: {row['lift']:.2f}, Support: {row['support']:.4f}, Confidence: {row['confidence']:.2%}")
        
        # 2. Calculate profitability
        print("\n2. Calculating bundle profitability...")
        profitability_df = calculate_bundle_profitability(df, rules)
        profitability_df.to_csv(output_dir / "bundle_profitability.csv", index=False)
        
        print(f"\nTop 5 Most Profitable Bundles:")
        for idx, row in profitability_df.head(5).iterrows():
            print(f"  {row['bundle']}")
            print(f"    Profit: ${row['estimated_profit']:,.2f}, Transactions: {row['num_transactions']}")
        
        # 3. Recommend bundle discounts
        print("\n3. Recommending bundle discount strategies...")
        recommendations_df = recommend_bundle_discounts(profitability_df)
        recommendations_df.to_csv(output_dir / "bundle_discount_recommendations.csv", index=False)
        
        print(f"\nTop 5 Bundle Discount Opportunities:")
        for idx, row in recommendations_df.head(5).iterrows():
            print(f"  {row['bundle']}")
            print(f"    Recommended discount: {row['recommended_discount']:.0f}%")
            print(f"    Projected profit increase: ${row['profit_increase']:,.2f} ({row['roi']:.1f}% ROI)")
        
        # 4. Find cross-category bundles
        print("\n4. Finding cross-category bundles...")
        cross_category = find_cross_category_bundles(df)
        
        if len(cross_category) > 0:
            cross_category.to_csv(output_dir / "cross_category_bundles.csv", index=False)
            print(f"Found {len(cross_category)} cross-category bundle opportunities")
        
        # 5. Create visualizations
        print("\n5. Creating visualizations...")
        visualize_bundles(profitability_df, recommendations_df, output_dir)
        
        # Calculate business impact
        print("\n=== Business Impact ===")
        total_bundle_profit = profitability_df['estimated_profit'].sum()
        total_potential_increase = recommendations_df['profit_increase'].sum()
        
        print(f"Current profit from top bundles: ${total_bundle_profit:,.2f}")
        print(f"Potential profit increase from bundling strategy: ${total_potential_increase:,.2f}")
        print(f"Number of actionable bundle opportunities: {len(recommendations_df)}")
        
    else:
        print("No complementary bundles found")
    
    print(f"\nOutputs saved to {output_dir}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Complementary Bundle Analysis")
    parser.add_argument("--in", dest="input_path", required=True)
    parser.add_argument("--out", dest="output_dir", required=True)
    args = parser.parse_args()
    
    run_complementary_bundle_analysis(args.input_path, args.output_dir)
