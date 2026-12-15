import json, joblib
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.config import DATA_PATH, MODEL_PATH, METRICS_PATH, FEATURES
from src.features import make_training_frame

def wmape(y,p): return float(np.abs(y-p).sum()/np.abs(y).sum()) if np.abs(y).sum() else 0.0
def main():
    if not DATA_PATH.exists(): raise FileNotFoundError("Run python -m src.generate_data first.")
    raw=pd.read_csv(DATA_PATH,parse_dates=["date"]); frame=make_training_frame(raw)
    cutoff=frame.date.quantile(.82); train=frame[frame.date<=cutoff]; test=frame[frame.date>cutoff]
    models={}; preds={}
    for name,loss,q in [("central","squared_error",None),("lower","quantile",.15),("upper","quantile",.85)]:
        args=dict(loss=loss,max_iter=220,learning_rate=.07,max_leaf_nodes=25,l2_regularization=1,random_state=42)
        if q is not None: args["quantile"]=q
        m=HistGradientBoostingRegressor(**args); m.fit(train[FEATURES],train.units_sold)
        models[name]=m; preds[name]=np.maximum(0,m.predict(test[FEATURES]))
    y=test.units_sold.to_numpy(); p=preds["central"]
    metrics={"model":"HistGradientBoostingRegressor","holdout_rows":int(len(test)),
      "mae":round(float(mean_absolute_error(y,p)),3),
      "rmse":round(float(np.sqrt(mean_squared_error(y,p))),3),
      "wmape":round(wmape(y,p),4),"r2":round(float(r2_score(y,p)),4),
      "holdout_start":str(test.date.min().date()),"holdout_end":str(test.date.max().date())}
    joblib.dump({"models":models,"features":FEATURES,"metrics":metrics},MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(json.dumps(metrics,indent=2)); print(f"Saved {MODEL_PATH}")
if __name__=="__main__": main()
