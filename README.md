# Brent Forecasting – Rolling Backtest

Rolling monthly forecasts for Brent Crude using:
- LSTM + Attention
- TCN + Attention
- XGBoost
- Linear Ensemble

Daily data:
- Brent (close target)
- WTI, DXY, USD/INR, VIX
- Yahoo Finance primary
- FRED secondary

Target:
recursive predictions for t+22 days(22trading days =  1 month)

Output:
one year backtest results with lstm, tcn, ridge, ensemble predictions and %difference between actual and ensemble


# Brent Crude Rolling Backtester
A quantitative research framework for recursively forecasting Brent crude prices using deep learning and structured ensemble methods.

The system performs **yearly rolling backtests**:
- Train on historical market data up to date t
- predict next date log returns and feed it again and predict for t+2, keep doing this for t+22 days 
- convert final predicted log returns to price
- Ensemble the models using historical NNLS weights (no look-ahead)

This engine is designed for **robust, leakage-free forecasting** suitable for production quant research.

---

## ✔ Current Models

### 1. LSTM + Attention
- Recursive forecasting of daily log-returns
- Multi-step prediction via sequence roll-forward

### 2. Temporal Convolutional Network (TCN)
- Causal convolutions
- Attention head 
 

### 3. Ridge Regression (coming next)
Planned addition:
- Monthly horizon drift predictor
- Low-variance baseline component for ensemble stability

---

## ✔ Ensemble Logic

### Current Method:
- NNLS non-negative weighting
- Fit using **previous month actuals**
- Apply weights to next month predictions

### Upcoming Enhancements:
- 12-month exponentially-decayed weight memory
- Ridge-constrained non-negative regression
- Monthly regime-based prior weighting

**No future data is ever used.**

---

### Workflow
1. `download_data.py`
2. `prepare_features.py`
3. `one_shot_backtest.py`
4. `shap_ridge.py`
6. Save excel in outputs/

Models run on GPU (PyTorch Lightning)

Config stored in `config/configs.py`





