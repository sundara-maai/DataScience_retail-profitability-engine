"""Task 6: Price Sensitivity Patterns
Identify patterns that reveal what discounts drive bulk purchases to optimize promotional spending.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


def analyze_discount_impact(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze the impact of discounts on purchase quantity and revenue.
    
    Args:
        df: Transaction DataFrame
        
    Returns:
        DataFrame with discount impact analysis
    """
    # Create discount bins
    df_copy = df.copy()
    df_copy['discount_bin'] = pd.cut(df_copy['discount_percentage'],
                                      bins=[-1, 0, 5, 10, 15, 100],
                                      labels=['No Discount', '1-5%', '6-10%', '11-15%', '>15%'])
    
    # Analyze by discount level
    discount_impact = df_copy.groupby('discount_bin').agg({
        'quantity': ['mean', 'median', 'sum'],
        'total_amount': ['mean', 'median', 'sum'],
        'transaction_id': 'nunique',
        'customer_id': 'nunique'
    }).round(2)
    
    discount_impact.columns = ['avg_quantity', 'median_quantity', 'total_quantity',
                               'avg_revenue', 'median_revenue', 'total_revenue',
                               'num_transactions', 'num_customers']
    
    # Calculate revenue per transaction
    discount_impact['revenue_per_transaction'] = (discount_impact['total_revenue'] / 
                                                   discount_impact['num_transactions'])
    
    return discount_impact


def find_bulk_purchase_triggers(df: pd.DataFrame, bulk_threshold: int = 3) -> pd.DataFrame:
    """Find which discount levels trigger bulk purchases.
    
    Args:
        df: Transaction DataFrame
        bulk_threshold: Minimum quantity to be considered bulk
        
    Returns:
        DataFrame with bulk purchase patterns
    """
    df_copy = df.copy()
    df_copy['is_bulk'] = (df_copy['quantity'] >= bulk_threshold).astype(int)
    df_copy['discount_bin'] = pd.cut(df_copy['discount_percentage'],
                                      bins=[-1, 0, 5, 10, 15, 100],
                                      labels=['No Discount', '1-5%', '6-10%', '11-15%', '>15%'])
    
    # Analyze bulk purchase rate by discount level
    bulk_analysis = df_copy.groupby('discount_bin').agg({
        'is_bulk': ['mean', 'sum'],
        'quantity': 'mean',
        'total_amount': ['mean', 'sum'],
        'transaction_id': 'count'
    }).round(4)
    
    bulk_analysis.columns = ['bulk_purchase_rate', 'total_bulk_purchases',
                            'avg_quantity', 'avg_revenue', 'total_revenue',
                            'num_transactions']
    
    # Calculate lift (how much more likely bulk purchase is vs baseline)
    baseline_bulk_rate = df_copy['is_bulk'].mean()
    bulk_analysis['bulk_lift'] = bulk_analysis['bulk_purchase_rate'] / baseline_bulk_rate
    
    return bulk_analysis


def analyze_category_price_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze price sensitivity by category.
    
    Args:
        df: Transaction DataFrame
        
    Returns:
        DataFrame with category-level price sensitivity
    """
    df_copy = df.copy()
    df_copy['discount_bin'] = pd.cut(df_copy['discount_percentage'],
                                      bins=[-1, 0, 5, 10, 100],
                                      labels=['No Discount', '1-5%', '6-10%', '>10%'])
    
    # Analyze by category and discount
    category_sensitivity = df_copy.groupby(['category', 'discount_bin']).agg({
        'quantity': 'mean',
        'total_amount': ['mean', 'sum'],
        'transaction_id': 'count'
    }).reset_index()
    
    category_sensitivity.columns = ['category', 'discount_bin', 'avg_quantity',
                                    'avg_revenue', 'total_revenue', 'num_transactions']
    
    # Calculate elasticity (% change in quantity per % discount)
    elasticity_results = []
    
    for category in df_copy['category'].unique():
        cat_data = df_copy[df_copy['category'] == category].copy()
        
        # Only consider transactions with some discount
        discounted = cat_data[cat_data['discount_percentage'] > 0]
        
        if len(discounted) > 10:
            # Calculate correlation between discount and quantity
            correlation = discounted['discount_percentage'].corr(discounted['quantity'])
            
            # Calculate average lift from discounting
            no_discount_qty = cat_data[cat_data['discount_percentage'] == 0]['quantity'].mean()
            with_discount_qty = discounted['quantity'].mean()
            
            if no_discount_qty > 0:
                qty_lift = (with_discount_qty - no_discount_qty) / no_discount_qty
            else:
                qty_lift = 0
            
            elasticity_results.append({
                'category': category,
                'price_quantity_correlation': correlation,
                'avg_discount': discounted['discount_percentage'].mean(),
                'quantity_lift_from_discount': qty_lift,
                'num_discounted_transactions': len(discounted)
            })
    
    elasticity_df = pd.DataFrame(elasticity_results)
    elasticity_df = elasticity_df.sort_values('quantity_lift_from_discount', ascending=False)
    
    return category_sensitivity, elasticity_df


def find_optimal_discount_levels(df: pd.DataFrame) -> pd.DataFrame:
    """Find optimal discount levels that maximize profit.
    
    Args:
        df: Transaction DataFrame
        
    Returns:
        DataFrame with optimal discount recommendations
    """
    df_copy = df.copy()
    
    # Calculate profit (assuming 40% margin)
    df_copy['estimated_profit'] = df_copy['total_amount'] * 0.40
    
    # Group by category and discount level
    df_copy['discount_bin'] = pd.cut(df_copy['discount_percentage'],
                                      bins=[-1, 0, 5, 10, 15, 20, 100],
                                      labels=['0%', '1-5%', '6-10%', '11-15%', '16-20%', '>20%'])
    
    profit_analysis = df_copy.groupby(['category', 'discount_bin']).agg({
        'estimated_profit': ['sum', 'mean'],
        'quantity': 'sum',
        'transaction_id': 'count'
    }).reset_index()
    
    profit_analysis.columns = ['category', 'discount_bin', 'total_profit', 
                               'avg_profit_per_transaction', 'total_quantity', 'num_transactions']
    
    # Find optimal discount for each category
    optimal_discounts = []
    
    for category in df_copy['category'].unique():
        cat_profit = profit_analysis[profit_analysis['category'] == category]
        
        if len(cat_profit) > 0:
            # Find discount level with highest total profit
            optimal_row = cat_profit.loc[cat_profit['total_profit'].idxmax()]
            
            optimal_discounts.append({
                'category': category,
                'optimal_discount_range': optimal_row['discount_bin'],
                'total_profit_at_optimal': optimal_row['total_profit'],
                'avg_profit_per_transaction': optimal_row['avg_profit_per_transaction'],
                'num_transactions': optimal_row['num_transactions']
            })
    
    optimal_df = pd.DataFrame(optimal_discounts)
    optimal_df = optimal_df.sort_values('total_profit_at_optimal', ascending=False)
    
    return profit_analysis, optimal_df


def visualize_price_sensitivity(df: pd.DataFrame, 
                                discount_impact: pd.DataFrame,
                                bulk_analysis: pd.DataFrame,
                                elasticity_df: pd.DataFrame,
                                output_dir: Path):
    """Create visualizations for price sensitivity analysis.
    
    Args:
        df: Transaction DataFrame
        discount_impact: Discount impact analysis
        bulk_analysis: Bulk purchase analysis
        elasticity_df: Category elasticity analysis
        output_dir: Directory to save plots
    """
    # 1. Discount impact on quantity and revenue
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    x_pos = range(len(discount_impact))
    axes[0].bar(x_pos, discount_impact['avg_quantity'].values, color='steelblue')
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(discount_impact.index, rotation=45, ha='right')
    axes[0].set_ylabel('Average Quantity per Transaction')
    axes[0].set_title('Discount Impact on Purchase Quantity', fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    
    axes[1].bar(x_pos, discount_impact['revenue_per_transaction'].values, color='coral')
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(discount_impact.index, rotation=45, ha='right')
    axes[1].set_ylabel('Revenue per Transaction ($)')
    axes[1].set_title('Discount Impact on Revenue per Transaction', fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "discount_impact.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Bulk purchase lift by discount
    plt.figure(figsize=(10, 6))
    x_pos = range(len(bulk_analysis))
    plt.bar(x_pos, bulk_analysis['bulk_lift'].values, color='teal')
    plt.axhline(y=1.0, color='red', linestyle='--', label='Baseline')
    plt.xticks(x_pos, bulk_analysis.index, rotation=45, ha='right')
    plt.ylabel('Bulk Purchase Lift (vs Baseline)')
    plt.title('Discount Impact on Bulk Purchases (3+ items)', fontweight='bold', fontsize=14)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "bulk_purchase_lift.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Category price sensitivity
    if len(elasticity_df) > 0:
        plt.figure(figsize=(10, 6))
        categories = elasticity_df['category'].values
        lifts = elasticity_df['quantity_lift_from_discount'].values
        
        colors = ['green' if x > 0 else 'red' for x in lifts]
        plt.barh(range(len(categories)), lifts, color=colors)
        plt.yticks(range(len(categories)), categories)
        plt.xlabel('Quantity Lift from Discounting')
        plt.title('Price Sensitivity by Category', fontweight='bold', fontsize=14)
        plt.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / "category_price_sensitivity.png", dpi=150, bbox_inches='tight')
        plt.close()


def run_price_sensitivity_analysis(input_path: str, output_dir: str):
    """Run complete price sensitivity analysis.
    
    Args:
        input_path: Path to input CSV
        output_dir: Directory to save outputs
    """
    from ..dataio import load_transactions
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading data...")
    df = load_transactions(input_path)
    
    print("\n=== Price Sensitivity Pattern Analysis ===")
    
    # 1. Overall discount impact
    print("\n1. Analyzing discount impact on purchases...")
    discount_impact = analyze_discount_impact(df)
    discount_impact.to_csv(output_dir / "discount_impact_analysis.csv")
    
    print("\nDiscount Impact Summary:")
    print(discount_impact[['avg_quantity', 'revenue_per_transaction']])
    
    # 2. Bulk purchase triggers
    print("\n2. Finding bulk purchase triggers...")
    bulk_analysis = find_bulk_purchase_triggers(df, bulk_threshold=3)
    bulk_analysis.to_csv(output_dir / "bulk_purchase_triggers.csv")
    
    print("\nBulk Purchase Lift by Discount:")
    print(bulk_analysis[['bulk_purchase_rate', 'bulk_lift']])
    
    # 3. Category-level price sensitivity
    print("\n3. Analyzing category price sensitivity...")
    category_sensitivity, elasticity_df = analyze_category_price_sensitivity(df)
    category_sensitivity.to_csv(output_dir / "category_price_sensitivity.csv", index=False)
    elasticity_df.to_csv(output_dir / "category_elasticity.csv", index=False)
    
    print("\nTop 3 Price-Sensitive Categories:")
    for idx, row in elasticity_df.head(3).iterrows():
        print(f"  {row['category']}: {row['quantity_lift_from_discount']:.2%} quantity lift")
    
    # 4. Find optimal discount levels
    print("\n4. Finding optimal discount levels...")
    profit_analysis, optimal_df = find_optimal_discount_levels(df)
    profit_analysis.to_csv(output_dir / "profit_by_discount.csv", index=False)
    optimal_df.to_csv(output_dir / "optimal_discounts.csv", index=False)
    
    print("\nOptimal Discount Levels by Category:")
    for idx, row in optimal_df.iterrows():
        print(f"  {row['category']}: {row['optimal_discount_range']} "
              f"(${row['total_profit_at_optimal']:,.2f} profit)")
    
    # 5. Create visualizations
    print("\n5. Creating visualizations...")
    visualize_price_sensitivity(df, discount_impact, bulk_analysis, elasticity_df, output_dir)
    
    # Calculate business impact
    print("\n=== Business Impact ===")
    total_discounted = df[df['discount_percentage'] > 0]['total_amount'].sum()
    total_revenue = df['total_amount'].sum()
    discount_pct_of_revenue = total_discounted / total_revenue * 100
    
    avg_discount = df[df['discount_percentage'] > 0]['discount_percentage'].mean()
    
    print(f"Total revenue: ${total_revenue:,.2f}")
    print(f"Revenue from discounted items: ${total_discounted:,.2f} ({discount_pct_of_revenue:.1f}%)")
    print(f"Average discount offered: {avg_discount:.1f}%")
    
    # Estimate savings from optimization
    # Assume we can reduce discount by 2% while maintaining 90% of volume
    current_discount_cost = total_discounted * (avg_discount / 100)
    optimized_discount_cost = total_discounted * 0.9 * ((avg_discount - 2) / 100)
    estimated_savings = current_discount_cost - optimized_discount_cost
    
    print(f"\nEstimated savings from discount optimization: ${estimated_savings:,.2f}")
    
    print(f"\nOutputs saved to {output_dir}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Price Sensitivity Pattern Analysis")
    parser.add_argument("--in", dest="input_path", required=True)
    parser.add_argument("--out", dest="output_dir", required=True)
    args = parser.parse_args()
    
    run_price_sensitivity_analysis(args.input_path, args.output_dir)
