"""Task 8: Return Chain Patterns
Identify toxic product combinations that lead to a cascade of returns.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder


def identify_return_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Identify transactions that contain returned items.
    
    Args:
        df: Transaction DataFrame
        
    Returns:
        DataFrame with return transaction analysis
    """
    # Mark transactions with returns
    transaction_returns = df.groupby('transaction_id').agg({
        'is_returned': ['sum', 'mean', 'count'],
        'total_amount': 'sum',
        'customer_id': 'first',
        'timestamp': 'first'
    }).reset_index()
    
    transaction_returns.columns = ['transaction_id', 'num_returns', 'return_rate',
                                   'num_items', 'total_amount', 'customer_id', 'timestamp']
    
    # Classify transactions
    transaction_returns['has_return'] = (transaction_returns['num_returns'] > 0).astype(int)
    transaction_returns['full_return'] = (transaction_returns['return_rate'] == 1.0).astype(int)
    transaction_returns['partial_return'] = ((transaction_returns['return_rate'] > 0) & 
                                             (transaction_returns['return_rate'] < 1.0)).astype(int)
    
    return transaction_returns


def find_return_product_pairs(df: pd.DataFrame, min_support: float = 0.001) -> pd.DataFrame:
    """Find product pairs frequently returned together.
    
    Args:
        df: Transaction DataFrame
        min_support: Minimum support threshold
        
    Returns:
        DataFrame with return chain rules
    """
    # Filter to only returned items
    returned_items = df[df['is_returned'] == True].copy()
    
    if len(returned_items) == 0:
        print("No returned items found")
        return pd.DataFrame()
    
    print(f"Analyzing {len(returned_items)} returned items across {returned_items['transaction_id'].nunique()} transactions")
    
    # Group by transaction to get products returned together
    return_baskets = returned_items.groupby('transaction_id')['product_id'].apply(list).values
    
    # Filter baskets with at least 2 items
    return_baskets = [basket for basket in return_baskets if len(basket) >= 2]
    
    if len(return_baskets) < 10:
        print(f"Only {len(return_baskets)} transactions with multiple returns - insufficient for pattern mining")
        return pd.DataFrame()
    
    print(f"Found {len(return_baskets)} transactions with multiple returned items")
    
    # Convert to one-hot encoded matrix
    te = TransactionEncoder()
    te_ary = te.fit(return_baskets).transform(return_baskets)
    basket_df = pd.DataFrame(te_ary, columns=te.columns_)
    
    # Try multiple support thresholds
    support_candidates = [min_support, 0.0005, 0.0001]
    
    for support in support_candidates:
        try:
            # Find frequent itemsets
            frequent_itemsets = apriori(basket_df, min_support=support, use_colnames=True, max_len=2)
            
            if len(frequent_itemsets) > 0:
                # Generate association rules
                rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)
                
                if len(rules) > 0:
                    # Filter to pairs only
                    rules = rules[rules['antecedents'].apply(len) == 1]
                    rules = rules[rules['consequents'].apply(len) == 1]
                    
                    # Clean up
                    rules['product_1'] = rules['antecedents'].apply(lambda x: list(x)[0])
                    rules['product_2'] = rules['consequents'].apply(lambda x: list(x)[0])
                    
                    # Add product details
                    rules = rules.merge(
                        df[['product_id', 'category', 'subcategory', 'brand']].drop_duplicates(),
                        left_on='product_1', right_on='product_id', how='left'
                    ).drop('product_id', axis=1)
                    
                    rules = rules.rename(columns={'category': 'category_1', 
                                                 'subcategory': 'subcategory_1',
                                                 'brand': 'brand_1'})
                    
                    rules = rules.merge(
                        df[['product_id', 'category', 'subcategory', 'brand']].drop_duplicates(),
                        left_on='product_2', right_on='product_id', how='left'
                    ).drop('product_id', axis=1)
                    
                    rules = rules.rename(columns={'category': 'category_2',
                                                 'subcategory': 'subcategory_2',
                                                 'brand': 'brand_2'})
                    
                    rules = rules.sort_values('lift', ascending=False)
                    
                    print(f"Found {len(rules)} return chain patterns with support={support}")
                    return rules
        except Exception as e:
            print(f"Support {support} failed: {e}")
            continue
    
    print("No return chain patterns found")
    return pd.DataFrame()


def find_category_return_chains(df: pd.DataFrame) -> pd.DataFrame:
    """Find category-level return patterns.
    
    Args:
        df: Transaction DataFrame
        
    Returns:
        DataFrame with category return chains
    """
    # Filter to returned items
    returned_items = df[df['is_returned'] == True].copy()
    
    if len(returned_items) == 0:
        return pd.DataFrame()
    
    # Group by transaction to get categories returned together
    return_baskets = returned_items.groupby('transaction_id')['category'].apply(list).values
    
    # Filter baskets with at least 2 items
    return_baskets = [basket for basket in return_baskets if len(basket) >= 2]
    
    if len(return_baskets) < 10:
        return pd.DataFrame()
    
    # Convert to one-hot encoded matrix
    te = TransactionEncoder()
    te_ary = te.fit(return_baskets).transform(return_baskets)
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


def analyze_return_sequences(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze temporal sequences of returns by customer.
    
    Args:
        df: Transaction DataFrame
        
    Returns:
        DataFrame with return sequence analysis
    """
    # Get customers with multiple returns
    customer_returns = df[df['is_returned'] == True].copy()
    customer_returns = customer_returns.sort_values(['customer_id', 'timestamp'])
    
    # Count returns per customer
    return_counts = customer_returns.groupby('customer_id').size().reset_index()
    return_counts.columns = ['customer_id', 'num_returns']
    
    # Get customers with 2+ returns
    repeat_returners = return_counts[return_counts['num_returns'] >= 2]['customer_id'].values
    
    if len(repeat_returners) == 0:
        return pd.DataFrame()
    
    # Analyze their return patterns
    repeat_return_data = customer_returns[customer_returns['customer_id'].isin(repeat_returners)]
    
    # Get category sequences
    category_sequences = repeat_return_data.groupby('customer_id')['category'].apply(list).reset_index()
    category_sequences.columns = ['customer_id', 'return_category_sequence']
    
    # Find common sequences
    sequence_counts = category_sequences['return_category_sequence'].apply(tuple).value_counts()
    
    sequence_df = pd.DataFrame({
        'sequence': [list(seq) for seq in sequence_counts.index],
        'count': sequence_counts.values,
        'sequence_length': [len(seq) for seq in sequence_counts.index]
    })
    
    sequence_df = sequence_df[sequence_df['sequence_length'] >= 2]
    sequence_df = sequence_df.sort_values('count', ascending=False)
    
    return sequence_df


def calculate_return_chain_impact(df: pd.DataFrame, 
                                  transaction_returns: pd.DataFrame) -> dict:
    """Calculate business impact of return chains.
    
    Args:
        df: Transaction DataFrame
        transaction_returns: Transaction return analysis
        
    Returns:
        Dictionary with impact metrics
    """
    # Calculate costs
    total_returns = df[df['is_returned'] == True]['total_amount'].sum()
    num_return_transactions = transaction_returns[transaction_returns['has_return'] == 1].shape[0]
    
    # Partial vs full returns
    partial_returns = transaction_returns[transaction_returns['partial_return'] == 1]
    full_returns = transaction_returns[transaction_returns['full_return'] == 1]
    
    impact = {
        'total_return_value': total_returns,
        'num_return_transactions': num_return_transactions,
        'num_partial_returns': len(partial_returns),
        'num_full_returns': len(full_returns),
        'partial_return_value': partial_returns['total_amount'].sum() if len(partial_returns) > 0 else 0,
        'full_return_value': full_returns['total_amount'].sum() if len(full_returns) > 0 else 0
    }
    
    return impact


def visualize_return_chains(transaction_returns: pd.DataFrame,
                            category_chains: pd.DataFrame,
                            output_dir: Path):
    """Create visualizations for return chain analysis.
    
    Args:
        transaction_returns: Transaction return analysis
        category_chains: Category return chains
        output_dir: Directory to save plots
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 1. Return transaction distribution
    return_types = ['No Returns', 'Partial Returns', 'Full Returns']
    return_counts = [
        (transaction_returns['has_return'] == 0).sum(),
        transaction_returns['partial_return'].sum(),
        transaction_returns['full_return'].sum()
    ]
    
    axes[0].bar(return_types, return_counts, color=['green', 'orange', 'red'])
    axes[0].set_ylabel('Number of Transactions')
    axes[0].set_title('Transaction Return Distribution', fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    
    # 2. Return rate by basket size
    transaction_returns['basket_size_bin'] = pd.cut(transaction_returns['num_items'],
                                                     bins=[0, 1, 2, 3, 5, 100],
                                                     labels=['1', '2', '3', '4-5', '6+'])
    
    return_by_size = transaction_returns.groupby('basket_size_bin')['has_return'].mean()
    
    axes[1].bar(range(len(return_by_size)), return_by_size.values, color='coral')
    axes[1].set_xticks(range(len(return_by_size)))
    axes[1].set_xticklabels(return_by_size.index)
    axes[1].set_xlabel('Basket Size (items)')
    axes[1].set_ylabel('Return Rate')
    axes[1].set_title('Return Rate by Basket Size', fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "return_chain_patterns.png", dpi=150, bbox_inches='tight')
    plt.close()


def run_return_chain_analysis(input_path: str, output_dir: str):
    """Run complete return chain pattern analysis.
    
    Args:
        input_path: Path to input CSV
        output_dir: Directory to save outputs
    """
    from ..dataio import load_transactions
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading data...")
    df = load_transactions(input_path)
    
    print("\n=== Return Chain Pattern Analysis ===")
    
    # 1. Identify return transactions
    print("\n1. Analyzing return transactions...")
    transaction_returns = identify_return_transactions(df)
    transaction_returns.to_csv(output_dir / "transaction_returns.csv", index=False)
    
    print(f"Total transactions: {len(transaction_returns):,}")
    print(f"Transactions with returns: {transaction_returns['has_return'].sum():,}")
    print(f"Partial returns: {transaction_returns['partial_return'].sum():,}")
    print(f"Full returns: {transaction_returns['full_return'].sum():,}")
    
    # 2. Find product-level return chains
    print("\n2. Finding product return chains...")
    product_chains = find_return_product_pairs(df)
    
    if len(product_chains) > 0:
        product_chains.to_csv(output_dir / "product_return_chains.csv", index=False)
        
        print(f"\nTop 5 Toxic Product Pairs:")
        for idx, row in product_chains.head(5).iterrows():
            print(f"  {row['product_1']} ({row['category_1']}) + {row['product_2']} ({row['category_2']})")
            print(f"    Lift: {row['lift']:.2f}, Support: {row['support']:.4f}")
    
    # 3. Find category-level return chains
    print("\n3. Finding category return chains...")
    category_chains = find_category_return_chains(df)
    
    if len(category_chains) > 0:
        category_chains.to_csv(output_dir / "category_return_chains.csv", index=False)
        
        print(f"\nTop 5 Category Return Chains:")
        for idx, row in category_chains.head(5).iterrows():
            print(f"  {row['category_1']} → {row['category_2']}")
            print(f"    Lift: {row['lift']:.2f}, Confidence: {row['confidence']:.2%}")
    
    # 4. Analyze return sequences
    print("\n4. Analyzing return sequences...")
    sequence_df = analyze_return_sequences(df)
    
    if len(sequence_df) > 0:
        sequence_df.to_csv(output_dir / "return_sequences.csv", index=False)
        print(f"Found {len(sequence_df)} repeat return sequences")
    
    # 5. Calculate business impact
    print("\n5. Calculating business impact...")
    impact = calculate_return_chain_impact(df, transaction_returns)
    
    impact_df = pd.DataFrame([impact])
    impact_df.to_csv(output_dir / "return_chain_impact.csv", index=False)
    
    print(f"\n=== Business Impact ===")
    print(f"Total return value: ${impact['total_return_value']:,.2f}")
    print(f"Transactions with returns: {impact['num_return_transactions']:,}")
    print(f"Partial return value: ${impact['partial_return_value']:,.2f}")
    print(f"Full return value: ${impact['full_return_value']:,.2f}")
    
    # Estimate savings from breaking return chains
    if len(product_chains) > 0 or len(category_chains) > 0:
        # Assume we can prevent 15% of chain returns
        estimated_savings = impact['total_return_value'] * 0.15
        print(f"\nEstimated savings from breaking return chains (15% reduction): ${estimated_savings:,.2f}")
    
    # 6. Create visualizations
    print("\n6. Creating visualizations...")
    visualize_return_chains(transaction_returns, category_chains, output_dir)
    
    print(f"\nOutputs saved to {output_dir}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Return Chain Pattern Analysis")
    parser.add_argument("--in", dest="input_path", required=True)
    parser.add_argument("--out", dest="output_dir", required=True)
    args = parser.parse_args()
    
    run_return_chain_analysis(args.input_path, args.output_dir)
