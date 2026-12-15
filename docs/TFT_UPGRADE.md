# Advanced milestone: Temporal Fusion Transformer (TFT)

The portfolio specification calls for Python, PyTorch, pytorch-forecasting, TFT, SHAP, FastAPI and Docker. This ZIP provides a runnable scikit-learn baseline first; it does **not** claim that TFT is already trained.

1. Install a PyTorch build compatible with your operating system and Python from https://pytorch.org/get-started/locally/.
2. Install a compatible `pytorch-forecasting` version using its current official instructions.
3. Convert the daily SKU-store data into `TimeSeriesDataSet`.
4. Use SKU and store as static categoricals; date, holiday, promotion and planned price as known time-varying inputs; historical units sold as the target.
5. Split chronologically and train a TFT for a 7–28 day horizon.
6. Compare against the included baseline on identical holdout dates using MAE, RMSE and WMAPE.
7. Add SHAP or TFT attention / variable-selection plots to explain forecast drivers.
8. Save the trained model and connect it to the existing FastAPI forecast contract.

The PDF's 15–20% WMAPE reduction is a target. Only report it if your own experiment measures it.
