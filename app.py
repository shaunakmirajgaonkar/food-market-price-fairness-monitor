
from pathlib import Path
import re
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from analytics import normalize, num, minmax, build_scored

st.set_page_config(page_title="Food Market Price Fairness Monitor", page_icon="🥕", layout="wide")

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"
ASSET=ROOT/"assets/food_price_fairness_dashboard_visual.svg"

st.markdown("""
<style>
.stApp{background:linear-gradient(180deg,#fbfdfc 0%,#f2f8fb 100%);color:#16364b}
.block-container{max-width:1540px;padding-top:1rem;padding-bottom:2rem}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid #dce7e5}
[data-testid="stSidebar"] *{color:#16364b!important}
.hero{background:linear-gradient(135deg,#effcf7,#eef7ff 55%,#fff4e8);border:1px solid #dce9e4;border-radius:26px;padding:28px 30px;margin-bottom:20px;box-shadow:0 12px 30px rgba(20,55,70,.05)}
.eyebrow{font-size:.74rem;font-weight:850;letter-spacing:.14em;color:#267c55;text-transform:uppercase}
.hero h1{font-size:2.34rem;line-height:1.08;margin:.35rem 0 .5rem;color:#16364b!important}
.hero p{color:#5e7185;max-width:1100px;margin:0;font-size:1rem}
.pill{display:inline-block;background:#fff;border:1px solid #d9e6e1;border-radius:999px;padding:7px 12px;margin:11px 6px 0 0;font-size:.82rem;font-weight:750;color:#35566a}
.card{background:#fff;border:1px solid #dce7e5;border-radius:18px;padding:16px;box-shadow:0 8px 24px rgba(20,50,70,.04)}
.label{font-size:.74rem;text-transform:uppercase;letter-spacing:.06em;font-weight:800;color:#75869a}
.value{font-size:1.9rem;font-weight:850;color:#16364b;margin-top:4px}
.sub{font-size:.78rem;color:#7b8b9d}
.section{font-size:1.18rem;font-weight:850;color:#18394e;margin:22px 0 10px}
.warning{background:#fff7e9;border:1px solid #efddb9;border-radius:15px;padding:14px 16px;color:#6b511f}
.safe{background:#f1fbf4;border:1px solid #cce8d1;border-radius:15px;padding:14px 16px;color:#315a3c}
.footer{text-align:center;color:#7b8d9c;font-size:.76rem;margin-top:18px}
</style>
""", unsafe_allow_html=True)

def safe_chart_counts(series,name):
    return series.astype(str).value_counts(dropna=False).rename_axis(name).reset_index(name="count")

st.sidebar.markdown("## 🥕 FairBasket Local")
st.sidebar.caption("Observe • Compare • Review")
page=st.sidebar.radio("Workspace",[
    "Dashboard","Price Register","Market Comparison","Item Analysis",
    "Supply & Transport","Weather & Demand","Variation Analytics",
    "Priority Review Queue","Scenario Lab","Reports & Export"
],label_visibility="collapsed")
st.sidebar.divider()

u1=st.sidebar.file_uploader("Upload authorized market-price CSV",type=["csv"])
u2=st.sidebar.file_uploader("Upload supply/transport CSV",type=["csv"])
u3=st.sidebar.file_uploader("Upload weather/demand CSV",type=["csv"])

price=normalize(pd.read_csv(u1) if u1 else pd.read_csv(DATA/"sample_market_prices.csv"))
supply=normalize(pd.read_csv(u2) if u2 else pd.read_csv(DATA/"sample_supply_transport_context.csv"))
weather=normalize(pd.read_csv(u3) if u3 else pd.read_csv(DATA/"sample_weather_demand_context.csv"))

required_price=["date","market_id","market_name","zone","item_id","item_name","wholesale_price","retail_price","observed_price","sample_quantity"]
required_supply=["date","market_id","market_name","zone","item_id","item_name","supply_availability","transport_pressure","lead_time_days","freight_cost_index","active_supplier_count"]
required_weather=["date","market_id","market_name","zone","item_id","item_name","temperature_c","rainfall_mm","demand_index","weather_pressure"]
for name,df,req in [("market-price",price,required_price),("supply/transport",supply,required_supply),("weather/demand",weather,required_weather)]:
    miss=[c for c in req if c not in df.columns]
    if miss:
        st.error(f"Missing {name} columns: {', '.join(miss)}")
        st.stop()

scored=build_scored(price,supply,weather)

zones=["All"]+sorted(scored.zone.astype(str).unique())
items=["All"]+sorted(scored.item_name.astype(str).unique())
bands=["All","Low","Moderate","High","Critical"]

sel_zone=st.sidebar.selectbox("Zone",zones)
sel_item=st.sidebar.selectbox("Food item",items)
sel_band=st.sidebar.selectbox("Fairness-attention band",bands)
threshold=st.sidebar.slider("Minimum attention score",0,100,0)

view=scored.copy()
if sel_zone!="All": view=view[view.zone==sel_zone]
if sel_item!="All": view=view[view.item_name==sel_item]
if sel_band!="All": view=view[view.fairness_band.astype(str)==sel_band]
view=view[view.fairness_attention_score>=threshold]

if view.empty:
    st.warning("No records match the current filters.")
    st.stop()

market_summary=view.groupby(["market_id","market_name","zone"],as_index=False).agg(
    attention_score=("fairness_attention_score","mean"),
    max_attention=("fairness_attention_score","max"),
    avg_price_deviation=("price_deviation_pct",lambda s: float(s.mean())),
    observations=("date","count"),
    items=("item_id","nunique")
)
market_summary["fairness_band"]=pd.cut(
    market_summary["max_attention"],
    [-.1,24.9,49.9,74.9,100.1],
    labels=["Low","Moderate","High","Critical"]
)

st.markdown("""
<div class="hero">
<div class="eyebrow">FOOD MARKET PRICES • LOCAL-FIRST • EXPLAINABLE FAIRNESS SCREENING</div>
<h1>Spot unusual food-price variation with market context.</h1>
<p>Combine locally supplied prices, supply availability, transport pressure, weather conditions and demand signals to prioritize qualified market-review opportunities.</p>
<span class="pill">🥕 Price Variation</span><span class="pill">📦 Supply</span><span class="pill">🚚 Transport</span>
<span class="pill">🌦️ Weather</span><span class="pill">📈 Demand</span><span class="pill">🗺️ Market Comparison</span><span class="pill">🔒 Local Processing</span>
</div>
""",unsafe_allow_html=True)

kpis=[
("Markets",market_summary.market_id.nunique(),"Markets in filter"),
("High / Critical",int((market_summary.max_attention>=50).sum()),"Markets needing review"),
("Critical",int((market_summary.max_attention>=75).sum()),"Highest attention band"),
("Items",view.item_id.nunique(),"Essential food items"),
("Avg deviation",f"{view.price_deviation_pct.abs().mean():.1f}%","Absolute price deviation")
]
cc=st.columns(5)
for c,(a,b,d) in zip(cc,kpis):
    c.markdown(f'<div class="card"><div class="label">{a}</div><div class="value">{b}</div><div class="sub">{d}</div></div>',unsafe_allow_html=True)

if page=="Dashboard":
    st.markdown('<div class="section">Fairness-monitor overview</div>',unsafe_allow_html=True)
    a,b,c=st.columns([1,1.25,1])
    with a:
        mix=safe_chart_counts(view.fairness_band,"band")
        mix["band"]=pd.Categorical(mix["band"],categories=bands[1:],ordered=True)
        mix=mix.sort_values("band")
        st.plotly_chart(px.pie(mix,names="band",values="count",hole=.62,title="Attention mix",template="plotly_white"),width="stretch")
    with b:
        fig=px.scatter(view,x="price_deviation_pct",y="fairness_attention_score",
                       size="sample_quantity",color="fairness_band",hover_name="market_name",
                       hover_data=["item_name","supply_availability","transport_pressure","demand_index"],
                       title="Price deviation × review pressure",template="plotly_white")
        fig.update_yaxes(range=[0,100]); st.plotly_chart(fig,width="stretch")
    with c:
        top=market_summary.sort_values("max_attention",ascending=False).head(8)
        st.plotly_chart(px.bar(top.sort_values("max_attention"),x="max_attention",y="market_name",
                               orientation="h",text_auto=".0f",range_x=[0,100],
                               title="Priority markets",template="plotly_white"),width="stretch")
    d,e=st.columns(2)
    with d:
        z=view.groupby("zone",as_index=False).agg(avg_attention=("fairness_attention_score","mean"),observations=("date","count"))
        st.plotly_chart(px.bar(z,x="zone",y="avg_attention",text_auto=".0f",range_y=[0,100],
                               title="Zone attention comparison",template="plotly_white"),width="stretch")
    with e:
        tr=view.groupby("item_name",as_index=False).agg(avg_deviation=("price_deviation_pct",lambda s:s.abs().mean()),
                                                        avg_attention=("fairness_attention_score","mean"))
        st.plotly_chart(px.bar(tr.sort_values("avg_attention"),x="avg_attention",y="item_name",orientation="h",
                               text_auto=".0f",range_x=[0,100],title="Item attention profile",template="plotly_white"),width="stretch")
    st.markdown('<div class="section">Current review table</div>',unsafe_allow_html=True)
    st.dataframe(view.sort_values("fairness_attention_score",ascending=False).head(80),width="stretch",hide_index=True)
    if ASSET.exists():
        with st.expander("Dashboard visual"):
            st.image(str(ASSET),width="stretch")

elif page=="Price Register":
    st.markdown('<div class="section">Market price register</div>',unsafe_allow_html=True)
    search=st.text_input("Search market, zone or food item")
    v=view.copy()
    if search:
        q=search.lower()
        mask=(v.market_name.str.lower().str.contains(q,na=False)|
              v.zone.str.lower().str.contains(q,na=False)|
              v.item_name.str.lower().str.contains(q,na=False))
        v=v[mask]
    st.dataframe(v.sort_values("fairness_attention_score",ascending=False),width="stretch",hide_index=True)

elif page=="Market Comparison":
    st.markdown('<div class="section">Market comparison</div>',unsafe_allow_html=True)
    summary=view.groupby(["market_name","zone"],as_index=False).agg(
        avg_price=("observed_price","mean"),
        avg_deviation=("price_deviation_pct",lambda s:s.abs().mean()),
        avg_attention=("fairness_attention_score","mean"),
        max_attention=("fairness_attention_score","max"),
        observations=("date","count")
    )
    a,b=st.columns(2)
    with a:
        st.plotly_chart(px.bar(summary.sort_values("avg_attention"),x="avg_attention",y="market_name",orientation="h",
                               text_auto=".0f",range_x=[0,100],title="Average market attention",template="plotly_white"),width="stretch")
    with b:
        st.plotly_chart(px.scatter(summary,x="avg_deviation",y="avg_attention",size="observations",color="zone",
                                   hover_name="market_name",range_y=[0,100],title="Price variation × market attention",template="plotly_white"),width="stretch")
    st.dataframe(summary.sort_values("max_attention",ascending=False),width="stretch",hide_index=True)

elif page=="Item Analysis":
    st.markdown('<div class="section">Food-item analysis</div>',unsafe_allow_html=True)
    summary=view.groupby("item_name",as_index=False).agg(
        avg_price=("observed_price","mean"),
        avg_abs_deviation=("price_deviation_pct",lambda s:s.abs().mean()),
        avg_attention=("fairness_attention_score","mean"),
        max_attention=("fairness_attention_score","max"),
        markets=("market_id","nunique")
    )
    a,b=st.columns(2)
    with a:
        st.plotly_chart(px.bar(summary.sort_values("avg_abs_deviation"),x="avg_abs_deviation",y="item_name",orientation="h",
                               text_auto=".1f",title="Average absolute price deviation",template="plotly_white"),width="stretch")
    with b:
        st.plotly_chart(px.bar(summary.sort_values("avg_attention"),x="avg_attention",y="item_name",orientation="h",
                               text_auto=".0f",range_x=[0,100],title="Item attention",template="plotly_white"),width="stretch")
    st.dataframe(summary.sort_values("max_attention",ascending=False),width="stretch",hide_index=True)

elif page=="Supply & Transport":
    st.markdown('<div class="section">Supply & transport context</div>',unsafe_allow_html=True)
    a,b=st.columns(2)
    with a:
        st.plotly_chart(px.scatter(view,x="supply_availability",y="fairness_attention_score",size="lead_time_days",
                                   color="transport_pressure",hover_name="market_name",range_x=[0,1],range_y=[0,100],
                                   title="Supply availability × attention",template="plotly_white"),width="stretch")
    with b:
        st.plotly_chart(px.scatter(view,x="transport_pressure",y="fairness_attention_score",size="freight_cost_index",
                                   color="zone",hover_name="market_name",range_x=[0,1],range_y=[0,100],
                                   title="Transport pressure × attention",template="plotly_white"),width="stretch")
    summary=view.groupby("zone",as_index=False).agg(
        supply_availability=("supply_availability","mean"),
        transport_pressure=("transport_pressure","mean"),
        lead_time_days=("lead_time_days","mean"),
        freight_cost_index=("freight_cost_index","mean")
    )
    st.dataframe(summary.sort_values("transport_pressure",ascending=False),width="stretch",hide_index=True)

elif page=="Weather & Demand":
    st.markdown('<div class="section">Weather & demand context</div>',unsafe_allow_html=True)
    a,b=st.columns(2)
    with a:
        st.plotly_chart(px.scatter(view,x="demand_index",y="fairness_attention_score",size="observed_price",
                                   color="item_name",hover_name="market_name",range_x=[0,1],range_y=[0,100],
                                   title="Demand × attention",template="plotly_white"),width="stretch")
    with b:
        st.plotly_chart(px.scatter(view,x="weather_pressure",y="fairness_attention_score",size="rainfall_mm",
                                   color="zone",hover_name="market_name",range_x=[0,1],range_y=[0,100],
                                   title="Weather pressure × attention",template="plotly_white"),width="stretch")
    trend=view.groupby("date",as_index=False).agg(avg_attention=("fairness_attention_score","mean"),avg_demand=("demand_index","mean"))
    st.plotly_chart(px.line(trend,x="date",y=["avg_attention","avg_demand"],markers=True,
                            title="Attention and demand trend",template="plotly_white"),width="stretch")

elif page=="Variation Analytics":
    st.markdown('<div class="section">Variation analytics</div>',unsafe_allow_html=True)
    # Daily cross-market spread for each item
    spread=view.groupby(["date","item_name"],as_index=False).agg(
        price_spread=("observed_price",lambda s: float(s.max()-s.min())),
        median_price=("observed_price","median"),
        avg_attention=("fairness_attention_score","mean")
    )
    spread["spread_pct"]=np.where(spread.median_price>0,spread.price_spread/spread.median_price*100,0)
    a,b=st.columns(2)
    with a:
        st.plotly_chart(px.line(spread,x="date",y="spread_pct",color="item_name",markers=False,
                                title="Cross-market price spread (%)",template="plotly_white"),width="stretch")
    with b:
        corr=view[["price_deviation_pct","supply_availability","transport_pressure","demand_index","weather_pressure","fairness_attention_score"]].corr(numeric_only=True).round(2)
        st.plotly_chart(px.imshow(corr,text_auto=True,aspect="auto",color_continuous_scale=["#eef7f2","#82cda7","#2d7fd4"],
                                  title="Signal correlation matrix",template="plotly_white"),width="stretch")
    st.dataframe(spread.sort_values("avg_attention",ascending=False).head(100),width="stretch",hide_index=True)

elif page=="Priority Review Queue":
    st.markdown('<div class="section">Priority market-review queue</div>',unsafe_allow_html=True)
    queue=view.copy()
    queue["review_focus"]=queue["primary_signal"]
    queue=queue[["date","market_id","market_name","zone","item_id","item_name","observed_price",
                 "price_deviation_pct","supply_availability","transport_pressure","demand_index",
                 "weather_pressure","fairness_attention_score","fairness_band","review_focus"]]
    queue=queue.sort_values(["fairness_attention_score","price_deviation_pct"],ascending=[False,False])
    st.dataframe(queue.head(120),width="stretch",hide_index=True)
    st.download_button("⬇️ Download priority review queue CSV",
                       queue.to_csv(index=False).encode(),
                       file_name="food_market_price_priority_review_queue.csv",mime="text/csv")

elif page=="Scenario Lab":
    st.markdown('<div class="section">Fairness Scenario Lab</div>',unsafe_allow_html=True)
    st.caption("Scenario controls change screening emphasis only. They do not establish price manipulation, collusion, market abuse, legality, or responsibility.")
    a,b,c,d,e=st.columns(5)
    with a: pw=st.slider("Price variation",10,60,38,2)
    with b: sw=st.slider("Supply pressure",5,40,18,2)
    with c: tw=st.slider("Transport",5,35,14,2)
    with d: dw=st.slider("Demand",5,35,13,2)
    with e: ww=st.slider("Weather",5,30,9,2)
    weights=np.array([pw,sw,tw,dw,ww],dtype=float)
    weights=weights/weights.sum()

    sc=view.copy()
    abs_dev=minmax(sc.price_deviation_pct.abs())
    supply_pressure=(1-sc.supply_availability.clip(0,1))
    transport=sc.transport_pressure.clip(0,1)
    demand=sc.demand_index.clip(0,1)
    weather=sc.weather_pressure.clip(0,1)
    sc["scenario_score"]=(100*(weights[0]*abs_dev+weights[1]*supply_pressure+weights[2]*transport+weights[3]*demand+weights[4]*weather)).clip(0,100).round(1)
    sc["scenario_change"]=(sc.scenario_score-sc.fairness_attention_score).round(1)
    st.dataframe(sc[["date","market_name","zone","item_name","fairness_attention_score","scenario_score","scenario_change","primary_signal"]]
                 .sort_values("scenario_score",ascending=False).head(120),width="stretch",hide_index=True)
    st.download_button("⬇️ Download scenario CSV",sc.to_csv(index=False).encode(),
                       file_name="food_market_price_scenario.csv",mime="text/csv")

elif page=="Reports & Export":
    st.markdown('<div class="section">Reports & export</div>',unsafe_allow_html=True)
    st.download_button("⬇️ Scored market-price records",view.to_csv(index=False).encode(),
                       file_name="food_market_price_scored.csv",mime="text/csv")
    st.download_button("⬇️ Market priority summary",market_summary.sort_values("max_attention",ascending=False).to_csv(index=False).encode(),
                       file_name="market_priority_summary.csv",mime="text/csv")
    st.download_button("⬇️ Supply/transport context",supply.to_csv(index=False).encode(),
                       file_name="supply_transport_context.csv",mime="text/csv")
    st.download_button("⬇️ Weather/demand context",weather.to_csv(index=False).encode(),
                       file_name="weather_demand_context.csv",mime="text/csv")

st.markdown("""
<div class="warning"><b>Important:</b> This platform provides price-variation screening and market-context analytics. A high score does not prove price manipulation, collusion, unfair trade practice, illegal conduct, hoarding, shortages, or responsibility. Use verified field data, established market procedures and qualified human review before consequential action.</div>
""",unsafe_allow_html=True)
st.markdown('<div class="footer">100% local CSV processing • No external APIs • Explainable heuristics • Human review required • Synthetic sample data</div>',unsafe_allow_html=True)
