"""Task 5: Cross-Category Discovery Engine
Find customers who heavily purchase in one category but haven't explored another profitable category.
Recommend gateway products that serve as bridges between categories.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict


def profile_customer_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Profile each customer's category spending and engagement.
    
    Args:
        df: Transaction DataFrame
        
    Returns:
        DataFrame with customer-category profiles
    """
    # Calculate spending and transaction counts by customer and category
    customer_category = df.groupby(['customer_id', 'category']).agg({
        'total_amount': 'sum',
        'transaction_id': 'nunique',
        'product_id': 'nunique'
    }).reset_index()
    
    customer_category.columns = ['customer_id', 'category', 'total_spent', 
                                  'num_transactions', 'num_products']
    
    # Calculate customer totals
    customer_totals = customer_category.groupby('customer_id').agg({
        'total_spent': 'sum',
        'num_transactions': 'sum'
    }).reset_index()
    customer_totals.columns = ['customer_id', 'customer_total_spent', 'customer_total_transactions']
    
    # Merge to get percentages
    customer_category = customer_category.merge(customer_totals, on='customer_id')
    customer_category['pct_of_spending'] = (customer_category['total_spent'] / 
                                             customer_category['customer_total_spent'] * 100)
    customer_category['pct_of_transactions'] = (customer_category['num_transactions'] / 
                                                 customer_category['customer_total_transactions'] * 100)
    
    return customer_category


def identify_category_specialists(customer_category: pd.DataFrame, 
                                  min_pct_spending: float = 60.0) -> pd.DataFrame:
    """Identify customers who are specialists in one category.
    
    Args:
        customer_category: Customer-category profile DataFrame
        min_pct_spending: Minimum percentage of spending in one category to be considered a specialist
        
    Returns:
        DataFrame with category specialists
    """
    # Find customers with >60% spending in one category
    specialists = customer_category[customer_category['pct_of_spending'] >= min_pct_spending].copy()
    specialists = specialists.sort_values(['category', 'total_spent'], ascending=[True, False])
    
    return specialists


def find_missing_categories(df: pd.DataFrame, specialists: pd.DataFrame) -> pd.DataFrame:
    """Find which profitable categories each specialist hasn't explored.
    
    Args:
        df: Transaction DataFrame
        specialists: DataFrame of category specialists
        
    Returns:
        DataFrame with missing category opportunities
    """
    # Calculate category profitability metrics
    category_profit = df.groupby('category').agg({
        'total_amount': ['sum', 'mean'],
        'transaction_id': 'nunique'
    }).reset_index()
    category_profit.columns = ['category', 'total_revenue', 'avg_transaction_value', 'num_transactions']
    category_profit['profit_score'] = (category_profit['total_revenue'] * 
                                       category_profit['avg_transaction_value'] / 1000)
    category_profit = category_profit.sort_values('profit_score', ascending=False)
    
    # Get all categories each customer has purchased from
    customer_categories_purchased = df.groupby('customer_id')['category'].apply(set).to_dict()
    
    # Find missing categories for each specialist
    opportunities = []
    
    for _, specialist in specialists.iterrows():
        customer_id = specialist['customer_id']
        primary_category = specialist['category']
        
        # Get categories this customer hasn't tried
        purchased_categories = customer_categories_purchased.get(customer_id, set())
        all_categories = set(df['category'].unique())
        missing_categories = all_categories - purchased_categories
        
        # For each missing category, calculate opportunity score
        for missing_cat in missing_categories:
            cat_profit = category_profit[category_profit['category'] == missing_cat]
            if len(cat_profit) > 0:
                opportunities.append({
                    'customer_id': customer_id,
                    'primary_category': primary_category,
                    'primary_spending': specialist['total_spent'],
                    'missing_category': missing_cat,
                    'missing_category_revenue': cat_profit.iloc[0]['total_revenue'],
                    'missing_category_avg_value': cat_profit.iloc[0]['avg_transaction_value'],
                    'opportunity_score': cat_profit.iloc[0]['profit_score']
                })
    
    opportunities_df = pd.DataFrame(opportunities)
    if len(opportunities_df) > 0:
        opportunities_df = opportunities_df.sort_values('opportunity_score', ascending=False)
    
    return opportunities_df


def find_gateway_products(df: pd.DataFrame, 
                         primary_category: str, 
                         target_category: str,
                         top_n: int = 5) -> pd.DataFrame:
    """Find gateway products that bridge two categories.
    
    Gateway products are items from the target category that are frequently
    purchased by customers who also buy from the primary category.
    
    Args:
        df: Transaction DataFrame
        primary_category: The category customers are already buying from
        target_category: The category we want to introduce them to
        top_n: Number of gateway products to return
        
    Returns:
        DataFrame with gateway product recommendations
    """
    # Find customers who buy from primary category
    primary_customers = df[df['category'] == primary_category]['customer_id'].unique()
    
    # Among those customers, find which target category products they buy
    target_products_by_primary_customers = df[
        (df['customer_id'].isin(primary_customers)) & 
        (df['category'] == target_category)
    ]
    
    if len(target_products_by_primary_customers) == 0:
        return pd.DataFrame()
    
    # Rank products by popularity and average rating (using purchase frequency as proxy)
    gateway_products = target_products_by_primary_customers.groupby(['product_id', 'subcategory']).agg({
        'customer_id': 'nunique',
        'transaction_id': 'nunique',
        'total_amount': ['sum', 'mean']
    }).reset_index()
    
    gateway_products.columns = ['product_id', 'subcategory', 'unique_customers', 
                                'unique_transactions', 'total_revenue', 'avg_price']
    
    # Calculate gateway score (popularity among primary category customers)
    gateway_products['gateway_score'] = (gateway_products['unique_customers'] * 
                                         gateway_products['unique_transactions'])
    gateway_products = gateway_products.sort_values('gateway_score', ascending=False).head(top_n)
    
    gateway_products['bridge'] = f"{primary_category} → {target_category}"
    
    return gateway_products


def generate_discovery_recommendations(df: pd.DataFrame, 
                                       opportunities: pd.DataFrame,
                                       top_n_bridges: int = 5) -> pd.DataFrame:
    """Generate actionable cross-category discovery recommendations.
    
    Args:
        df: Transaction DataFrame
        opportunities: DataFrame with missing category opportunities
        top_n_bridges: Number of top category bridges to analyze
        
    Returns:
        DataFrame with recommendations
    """
    if len(opportunities) == 0:
        return pd.DataFrame()
    
    # Find top category bridges (primary → missing pairs)
    top_bridges = opportunities.groupby(['primary_category', 'missing_category']).agg({
        'customer_id': 'count',
        'primary_spending': 'sum',
        'opportunity_score': 'mean'
    }).reset_index()
    
    top_bridges.columns = ['primary_category', 'target_category', 'num_customers', 
                          'total_primary_spending', 'avg_opportunity_score']
    top_bridges = top_bridges.sort_values('num_customers', ascending=False).head(top_n_bridges)
    
    # For each bridge, find gateway products
    recommendations = []
    
    for _, bridge in top_bridges.iterrows():
        gateway_products = find_gateway_products(df, 
                                                 bridge['primary_category'], 
                                                 bridge['target_category'],
                                                 top_n=3)
        
        if len(gateway_products) > 0:
            recommendations.append({
                'bridge': f"{bridge['primary_category']} → {bridge['target_category']}",
                'num_target_customers': bridge['num_customers'],
                'total_current_spending': bridge['total_primary_spending'],
                'opportunity_score': bridge['avg_opportunity_score'],
                'gateway_products': gateway_products['product_id'].tolist()[:3],
                'gateway_subcategories': gateway_products['subcategory'].tolist()[:3],
                'recommendation': f"Recommend {bridge['target_category']} products to {bridge['primary_category']} specialists"
            })
    
    recommendations_df = pd.DataFrame(recommendations)
    return recommendations_df


def run_category_discovery_analysis(input_path: str, output_dir: str):
    """Run complete cross-category discovery analysis.
    
    Args:
        input_path: Path to input CSV
        output_dir: Directory to save outputs
    """
    from ..dataio import load_transactions
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading data...")
    df = load_transactions(input_path)
    
    print("\n=== Cross-Category Discovery Analysis ===")
    
    # Profile customers by category
    print("\n1. Profiling customer category preferences...")
    customer_category = profile_customer_categories(df)
    customer_category.to_csv(output_dir / "customer_category_profiles.csv", index=False)
    
    # Identify category specialists
    print("\n2. Identifying category specialists...")
    specialists = identify_category_specialists(customer_category, min_pct_spending=60.0)
    specialists.to_csv(output_dir / "category_specialists.csv", index=False)
    print(f"Found {len(specialists)} category specialists")
    
    # Distribution of specialists by category
    specialist_dist = specialists.groupby('category').size().sort_values(ascending=False)
    print("\nSpecialist distribution by category:")
    for cat, count in specialist_dist.items():
        print(f"  {cat}: {count} specialists")
    
    # Find missing category opportunities
    print("\n3. Finding missing category opportunities...")
    opportunities = find_missing_categories(df, specialists)
    opportunities.to_csv(output_dir / "missing_category_opportunities.csv", index=False)
    print(f"Found {len(opportunities)} cross-category opportunities")
    
    # Generate recommendations
    print("\n4. Generating gateway product recommendations...")
    recommendations = generate_discovery_recommendations(df, opportunities, top_n_bridges=10)
    recommendations.to_csv(output_dir / "category_discovery_recommendations.csv", index=False)
    
    if len(recommendations) > 0:
        print(f"\nTop 5 Category Bridges:")
        for idx, row in recommendations.head(5).iterrows():
            print(f"\n  {idx+1}. {row['bridge']}")
            print(f"     Target customers: {row['num_target_customers']}")
            print(f"     Current spending: ${row['total_current_spending']:,.2f}")
            print(f"     Gateway subcategories: {', '.join(row['gateway_subcategories'][:3])}")
        
        # Calculate business impact
        total_target_customers = recommendations['num_target_customers'].sum()
        total_current_spending = recommendations['total_current_spending'].sum()
        avg_opportunity = recommendations['opportunity_score'].mean()
        
        print(f"\n=== Business Impact ===")
        print(f"Total customers with discovery opportunities: {total_target_customers:,}")
        print(f"Current spending by these customers: ${total_current_spending:,.2f}")
        print(f"Average opportunity score: {avg_opportunity:.2f}")
        
        # Estimate potential revenue (assume 10% conversion with 20% category spending increase)
        estimated_new_revenue = total_current_spending * 0.10 * 0.20
        print(f"Estimated new revenue potential (10% conversion, 20% increase): ${estimated_new_revenue:,.2f}")
    
    print(f"\nOutputs saved to {output_dir}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Cross-Category Discovery Engine")
    parser.add_argument("--in", dest="input_path", required=True)
    parser.add_argument("--out", dest="output_dir", required=True)
    args = parser.parse_args()
    
    run_category_discovery_analysis(args.input_path, args.output_dir)
