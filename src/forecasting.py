import joblib, numpy as np, pandas as pd
from src.config import MODEL_PATH, DATA_PATH, FEATURES

def forecast_series(sku_id,store_id,horizon=14,promotion=0,price=None):
    if not 1<=horizon<=28: raise ValueError("horizon must be between 1 and 28 days")
    if not MODEL_PATH.exists(): raise FileNotFoundError("Train first with python -m src.train")
    bundle=joblib.load(MODEL_PATH); hist=pd.read_csv(DATA_PATH,parse_dates=["date"])
    s=hist[(hist.sku_id==sku_id)&(hist.store_id==store_id)].sort_values("date")
    if s.empty: raise ValueError("Unknown SKU/store combination")
    vals=s.units_sold.astype(float).tolist(); last=s.date.max()
    px=float(price if price is not None else s.price.iloc[-1]); output=[]
    for step in range(1,horizon+1):
        d=last+pd.Timedelta(days=step); dow=d.dayofweek
        row={"sku_id":sku_id,"store_id":store_id,"day_of_week":dow,"month":d.month,"day_of_year":d.dayofyear,
        "is_weekend":int(dow>=5),"is_holiday":int((d.month,d.day) in {(1,1),(8,15),(10,2),(12,25)}),
        "promotion":int(promotion),"price":px,"lag_1":vals[-1],"lag_7":vals[-7],"lag_14":vals[-14],
        "lag_28":vals[-28],"rolling_mean_7":float(np.mean(vals[-7:])),"rolling_mean_28":float(np.mean(vals[-28:]))}
        x=pd.DataFrame([row])[FEATURES]; point=max(0,float(bundle["models"]["central"].predict(x)[0]))
        low=max(0,float(bundle["models"]["lower"].predict(x)[0])); high=max(point,float(bundle["models"]["upper"].predict(x)[0]))
        output.append({"date":d,"forecast":round(point,1),"lower_15":round(min(low,point),1),"upper_85":round(high,1)})
        vals.append(point)
    return pd.DataFrame(output)
