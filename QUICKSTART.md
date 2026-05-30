# Quick Start Guide

This guide will help you get started with the Profitability Engine project in under 5 minutes.

## Prerequisites

-   **Python 3.11+** installed on your system
-   **uv** package manager (will be installed automatically if not present)
-   **Just** command runner (will be installed automatically if not present)

## Installation

### Option 1: Using Just (Recommended)

```bash
# Navigate to the project directory
cd profitability-engine-v2

# Install dependencies
just setup

# Run all analyses
just all

# Compare baseline vs method side-by-side
just compare
```
### Option 2: Manual Setup

```bash

# Navigate to the project directory
cd profitability-engine-v2

# Install dependencies with uv
uv sync

# Run a specific component
uv run python -m profitability_engine.eda --in data/raw/retail_dataset.csv --out outputs/eda
```

## Running Individual Components

You can run each component separately using `just`:

```bash
# Run Exploratory Data Analysis
just eda

# Run Recommender Systems (3 tasks)
just recommender

# Run Pattern Mining (3 tasks)
just pattern-mining

# Run Forecasting (3 tasks)
just forecasting

# Run Anomaly Detection (3 tasks)
just anomaly
```

## Viewing Results

All outputs are saved to the `outputs/` directory, organized by component:

-   **`outputs/eda/`**: Exploratory data analysis visualizations and summaries
-   **`outputs/recommender/`**: Recommendation engine results and metrics
-   **`outputs/pattern_mining/`**: Pattern mining discoveries and business insights
-   **`outputs/forecasting/`**: Forecasts with backtesting results
-   **`outputs/anomaly_detection/`**: Anomaly and fraud detection results

## Project Commands

View all available commands:

```bash
just --list
```

Clean all outputs:

```bash
just clean
```

Format code:

```bash
just format
```

Lint code:

```bash
just lint
```



