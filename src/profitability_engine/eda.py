"""Exploratory Data Analysis module."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from .dataio import load_transactions, get_data_summary


def generate_eda_report(df: pd.DataFrame, output_dir: Path):
    """Generate comprehensive EDA outputs.
    
    Args:
        df: Transaction DataFrame
        output_dir: Directory to save outputs
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Basic statistics
    print("Generating descriptive statistics...")
    desc = df.describe(include='all').T
    desc.to_csv(output_dir / "describe.csv")
    
    # 2. Sample head
    df.head(20).to_csv(output_dir / "sample_head.csv", index=False)
    
    # 3. Missingness analysis
    missing = pd.DataFrame({
        'column': df.columns,
        'missing_count': df.isnull().sum().values,
        'missing_pct': (df.isnull().sum() / len(df) * 100).values
    })
    missing = missing[missing['missing_count'] > 0].sort_values('missing_count', ascending=False)
    missing.to_csv(output_dir / "missingness.csv", index=False)
    
    # 4. Histograms for numerical columns
    print("Creating histograms...")
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Limit to key columns
    key_numerical = [col for col in ['quantity', 'unit_price', 'discount_percentage', 
                                      'final_price', 'total_amount', 'age'] 
                     if col in numerical_cols]
    
    if key_numerical:
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        for idx, col in enumerate(key_numerical[:6]):
            df[col].hist(bins=50, ax=axes[idx], edgecolor='black')
            axes[idx].set_title(f'Distribution of {col}')
            axes[idx].set_xlabel(col)
            axes[idx].set_ylabel('Frequency')
        plt.tight_layout()
        plt.savefig(output_dir / "histograms.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    # 5. Revenue over time
    if 'timestamp' in df.columns and 'total_amount' in df.columns:
        print("Creating revenue time series...")
        df_time = df.copy()
        df_time['date'] = pd.to_datetime(df_time['timestamp']).dt.date
        daily_revenue = df_time.groupby('date')['total_amount'].sum().reset_index()
        
        plt.figure(figsize=(14, 6))
        plt.plot(daily_revenue['date'], daily_revenue['total_amount'], linewidth=1)
        plt.title('Daily Revenue Over Time', fontsize=14, fontweight='bold')
        plt.xlabel('Date')
        plt.ylabel('Total Revenue ($)')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / "daily_revenue.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    # 6. Scatter plots
    print("Creating scatter plots...")
    if all(col in df.columns for col in ['unit_price', 'quantity', 'total_amount']):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Price vs Quantity
        axes[0].scatter(df['unit_price'], df['quantity'], alpha=0.3, s=10)
        axes[0].set_xlabel('Unit Price ($)')
        axes[0].set_ylabel('Quantity')
        axes[0].set_title('Unit Price vs Quantity')
        axes[0].grid(True, alpha=0.3)
        
        # Quantity vs Total Amount
        axes[1].scatter(df['quantity'], df['total_amount'], alpha=0.3, s=10)
        axes[1].set_xlabel('Quantity')
        axes[1].set_ylabel('Total Amount ($)')
        axes[1].set_title('Quantity vs Total Amount')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / "scatter.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    # 7. Category analysis
    if 'category' in df.columns:
        print("Analyzing categories...")
        category_stats = df.groupby('category').agg({
            'total_amount': ['sum', 'mean', 'count']
        }).round(2)
        category_stats.columns = ['total_revenue', 'avg_transaction', 'transaction_count']
        category_stats = category_stats.sort_values('total_revenue', ascending=False)
        category_stats.to_csv(output_dir / "category_analysis.csv")
        
        # Category revenue visualization
        plt.figure(figsize=(10, 6))
        category_stats['total_revenue'].plot(kind='bar', color='steelblue')
        plt.title('Total Revenue by Category', fontsize=14, fontweight='bold')
        plt.xlabel('Category')
        plt.ylabel('Total Revenue ($)')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(output_dir / "category_revenue.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    # 8. Customer segment analysis
    if 'customer_segment' in df.columns:
        print("Analyzing customer segments...")
        segment_stats = df.groupby('customer_segment').agg({
            'customer_id': 'nunique',
            'total_amount': ['sum', 'mean']
        }).round(2)
        segment_stats.columns = ['unique_customers', 'total_revenue', 'avg_transaction']
        segment_stats = segment_stats.sort_values('total_revenue', ascending=False)
        segment_stats.to_csv(output_dir / "segment_analysis.csv")
    
    print(f"EDA complete. Outputs saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Run EDA on retail dataset")
    parser.add_argument("--in", dest="input_path", required=True, help="Path to input CSV")
    parser.add_argument("--out", dest="output_dir", required=True, help="Output directory")
    args = parser.parse_args()
    
    print(f"Loading data from {args.input_path}...")
    df = load_transactions(args.input_path)
    
    print("\n=== Dataset Summary ===")
    summary = get_data_summary(df)
    for key, value in summary.items():
        print(f"{key}: {value}")
    
    print("\n=== Running EDA ===")
    generate_eda_report(df, args.output_dir)


if __name__ == "__main__":
    main()
