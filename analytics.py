
import numpy as np
import pandas as pd

def normalize(df):
    x=df.copy()
    x.columns=[str(c).strip().lower().replace("-","_").replace(" ","_") for c in x.columns]
    return x

def num(s, default=0):
    return pd.to_numeric(s, errors="coerce").fillna(default)

def minmax(s):
    s=num(s)
    lo=float(s.min()); hi=float(s.max())
    if hi <= lo:
        return pd.Series(0.5, index=s.index)
    return (s-lo)/(hi-lo)

def build_scored(price, supply, weather):
    p=price.copy()
    p["date"]=pd.to_datetime(p["date"],errors="coerce")
    for c in ["observed_price","wholesale_price","retail_price","sample_quantity"]:
        p[c]=num(p[c])
    s=supply.copy()
    s["date"]=pd.to_datetime(s["date"],errors="coerce")
    for c in ["supply_availability","transport_pressure","lead_time_days","freight_cost_index","active_supplier_count"]:
        s[c]=num(s[c])
    w=weather.copy()
    w["date"]=pd.to_datetime(w["date"],errors="coerce")
    for c in ["temperature_c","rainfall_mm","demand_index","weather_pressure"]:
        w[c]=num(w[c])
    keys=["date","market_id","item_id"]
    x=p.merge(s[keys+["supply_availability","transport_pressure","lead_time_days","freight_cost_index","active_supplier_count"]],on=keys,how="left")
    x=x.merge(w[keys+["temperature_c","rainfall_mm","demand_index","weather_pressure"]],on=keys,how="left")
    baseline=x.groupby(["date","item_id"])["observed_price"].transform("median")
    x["price_deviation_pct"]=np.where(baseline>0,(x["observed_price"]-baseline)/baseline*100,0)
    abs_dev=minmax(x["price_deviation_pct"].abs())
    supply_pressure=(1-x["supply_availability"].clip(0,1))
    transport=x["transport_pressure"].clip(0,1)
    demand=x["demand_index"].clip(0,1)
    weather=x["weather_pressure"].clip(0,1)
    x["fairness_attention_score"]=(100*(.38*abs_dev+.18*supply_pressure+.14*transport+.13*demand+.09*weather)).clip(0,100).round(1)
    x["fairness_band"]=pd.cut(x["fairness_attention_score"],[-.1,24.9,49.9,74.9,100.1],labels=["Low","Moderate","High","Critical"])
    x["primary_signal"]=np.select(
        [abs_dev>=.70,supply_pressure>=.65,transport>=.65,demand>=.75,weather>=.70],
        ["Price variation","Supply pressure","Transport pressure","Demand pressure","Weather pressure"],
        default="Mixed context")
    return x
