import pandas as pd
def make_training_frame(df):
    chunks=[]
    for _, group in df.sort_values("date").groupby(["sku_id","store_id"], sort=False):
        g=group.copy()
        g["date"]=pd.to_datetime(g["date"])
        g["day_of_week"]=g.date.dt.dayofweek
        g["month"]=g.date.dt.month
        g["day_of_year"]=g.date.dt.dayofyear
        g["is_weekend"]=(g.day_of_week>=5).astype(int)
        for lag in (1,7,14,28): g[f"lag_{lag}"]=g.units_sold.shift(lag)
        for w in (7,28): g[f"rolling_mean_{w}"]=g.units_sold.shift(1).rolling(w).mean()
        chunks.append(g)
    return pd.concat(chunks,ignore_index=True).dropna().reset_index(drop=True)
