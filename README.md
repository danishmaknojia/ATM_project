# ATM.com Advance Repayment Prediction

Predictive modeling project for first-time cash advance repayment prediction using machine learning.

## Overview

This project builds production-ready machine learning models to predict which first-time advance users will repay within 30 days, enabling better risk management and profitability.

## Key Features

- **Rigorous Data Engineering**: Time-gated features to prevent data leakage
- **Chronological Validation**: Train/test split simulates real-world deployment
- **Multiple Model Comparison**: LightGBM, XGBoost, and Random Forest
- **Feature Engineering**: Balance and transaction features with recency analysis
- **Comprehensive Evaluation**: Precision@K, ROC-AUC, and Average Precision metrics

## Project Structure

```
ATM/
├── main_final.ipynb              # Main analysis notebook
├── notebooks_drafts/              # Draft notebooks
│   ├── AIPI590_ATM_proj_visualization.ipynb
│   └── exploratory.ipynb
├── atm_data/                     # Data files (not in repo - sensitive)
└── README.md
```

## Methodology

### Data Processing
- Time-gating: Only pre-decision data used for features
- Chronological split: 80% train / 20% test
- Feature engineering from balance and transaction history
- Zero data leakage guarantee

### Models Evaluated
- **LightGBM**: Gradient boosting with tree-based learning
- **XGBoost**: Extreme gradient boosting
- **Random Forest**: Ensemble of decision trees

### Key Insights
- Balance features provide foundational predictive signal
- Transaction features highly predictive when available
- Recency features (last 7-14 days) most important
- Models achieve significant improvement over baseline

## Results

All models significantly outperform baseline performance:
- Random Forest: Best Precision@K at top 10%
- XGBoost: Strong performance across all metrics
- LightGBM: Fast inference with good interpretability

## Requirements

- Python 3.8+
- pandas
- numpy
- scikit-learn
- lightgbm
- xgboost
- matplotlib
- seaborn
- shap
- pygam

## Usage

1. Ensure data files are in `atm_data/` directory
2. Run `main_final.ipynb` notebook
3. Follow cells sequentially for full analysis

## Notes

- Data files are excluded from repository for privacy
- Models are production-ready with proper validation
- All visualizations and metrics included in notebook


