"""Data loading and preprocessing utilities."""
from pathlib import Path
import pandas as pd
import numpy as np


def load_transactions(csv_path: str | Path) -> pd.DataFrame:
    """Load retail transaction data from CSV file.
    
    Args:
        csv_path: Path to the CSV file
        
    Returns:
        DataFrame with parsed timestamps and normalized columns
    """
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    
    # Parse timestamp column
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    
    # Parse return_date if present
    if "return_date" in df.columns:
        df["return_date"] = pd.to_datetime(df["return_date"], errors="coerce")
    
    return df


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add additional temporal features for analysis.
    
    Args:
        df: DataFrame with timestamp column
        
    Returns:
        DataFrame with additional temporal features
    """
    df = df.copy()
    
    if "timestamp" in df.columns:
        df["date"] = df["timestamp"].dt.date
        df["quarter"] = df["timestamp"].dt.quarter
        df["week_of_year"] = df["timestamp"].dt.isocalendar().week
        
    return df


def get_data_summary(df: pd.DataFrame) -> dict:
    """Generate summary statistics for the dataset.
    
    Args:
        df: Transaction DataFrame
        
    Returns:
        Dictionary with key statistics
    """
    summary = {
        "total_records": len(df),
        "total_transactions": df["transaction_id"].nunique() if "transaction_id" in df.columns else None,
        "total_customers": df["customer_id"].nunique() if "customer_id" in df.columns else None,
        "total_products": df["product_id"].nunique() if "product_id" in df.columns else None,
        "date_range": (df["timestamp"].min(), df["timestamp"].max()) if "timestamp" in df.columns else None,
        "total_revenue": df["total_amount"].sum() if "total_amount" in df.columns else None,
    }
    return summary
