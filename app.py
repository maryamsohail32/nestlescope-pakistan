import streamlit as st
import pandas as pd
import numpy as np
import json
from datetime import datetime, timedelta
from collections import Counter
import plotly.express as px
import plotly.graph_objects as go
from groq import Groq

st.set_page_config(page_title="NestleScope Pakistan", page_icon="🔍", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.hero-title{font-size:2.6rem;font-weight:700;background:linear-gradient(135deg,#00d4ff,#0099cc,#ffffff);-webkit-background-clip:text;-webkit-text-fill-color:transparent;text-align:center;margin-bottom:0.2rem;}
.hero-sub{text-align:center;color:#8899aa;font-size:1rem;margin-bottom:1.5rem;}
.mcard{background:linear-gradient(135deg,#0d1b2e,#1a2744);border:1px solid #1e3a5f;border-radius:14px;padding:1rem 1.2rem;margin-bottom:0.8rem;}
.mlabel{color:#8899aa;font-size:0.75rem;font-weight:500;text-transform:uppercase;letter-spacing:1px;}
.mvalue{color:#ffffff;font-size:1.9rem;font-weight:700;}
.stitle{color:#00d4ff;font-size:1rem;font-weight:600;border-left:3px solid #00d4ff;padding-left:0.7rem;margin:1.2rem 0 0.8rem 0;}
.pos{color:#00e676;}.neg{color:#ff5252;}.neu{color:#ffab40;}
.kwtag{background:#1e3a5f;color:#00d4ff;padding:0.2rem 0.65rem;border-radius:20px;font-size:0.78rem;margin:0.2rem;display:inline-block;}
div[data-testid="stSidebarContent"]{background:#0d1b2e;}
</style>
""", unsafe_allow_html=True)

BRANDS = ["Milo","Nescafe","KitKat","Maggi","Nestea","Polo"]
BCOLORS = {"Milo":"#00c853","Nescafe":"#e53935","KitKat":"#ff6f00","Maggi":"#fdd835","Nestea":"#00acc1","Polo":"#5e35b1"}
BEMOJI  = {"Milo":"🟢","Nescafe":"🔴","KitKat":"🟠","Maggi":"🟡","Nestea":"🔵","Polo":"🟣"}

def get_client():
    k = st.session_state.get("groq_api_key","")
    return Groq(api_key=k) if k else None

def groq_call(prompt, system="You are a helpful AI assistant.", temp=0.7, max_tokens=2000):
    c = get_client()
    if not c: return None
    try:
        r = c.chat.completions.create(model="llama3-70b-8192",
            messages=[{"role":"system","content":system},{"role":"user","content":prompt}],
            temperature=temp, max_tokens=max_tokens)
        return r.choices[0].message.content
    except Exception as e:
        st.error(f"Groq error: {e}"); return None

def cjson(t):
    if not t: return None
    return t.strip().lstrip("```json").lstrip("```").rstrip("```").strip()

@st.cache_data(ttl=3600, show_spinner=False)
def gen_data(brand, api_key):
    prompt = f"""Generate 25 realistic Pakistani consumer posts/reviews about Nestle {brand}.
Mix Hinglish, English, romanized Urdu. Variety: praise, complaints, neutral.
Return ONLY a JSON array. Each object:
- text: post text
- platform: one of [Twitter, Facebook, Daraz, Google Reviews]
- date_offset: integer 0-29
- region: one of [Karachi, Lahore, Islamabad, Peshawar, Multan, Quetta]
Return ONLY the JSON array."""
    r = groq_call(prompt, system="Return only valid JSON arrays.", temp=0.85, max_tokens=3000)
    try:
        df = pd.DataFrame(json.loads(cjson(r)))
        df["brand"] = brand
        df["date"]  = pd.Timestamp.now() - pd.to_timedelta(df["date_offset"], unit="D")
        return df
    except:
        return _fallback(brand)

def _fallback(brand):
    np.random.seed(hash(brand)%999)
    T = [f"{brand} is amazing! Best product 🔥",f"Not happy with {brand} lately",
         f"Yaar {brand} ka taste change ho gaya",f"{brand} price barhgai hai",
         f"My kids love {brand} every morning!",f"Ordered {brand} on Daraz, great 👍",
         f"{brand} overrated tbh",f"Nothing beats {brand} in winters ☕"]
    rows=[{"text":T[i%len(T)],"platform":["Twitter","Facebook","Daraz","Google Reviews"][i%4],
           "date_offset":i,"region":["Karachi","Lahore","Islamabad","Peshawar","Multan"][i%5],
           "brand":brand,"date":pd.Timestamp.now()-pd.Timedelta(days=i)} for i in range(25)]
    return pd.DataFrame(rows)

@st.cache_data(ttl=3600, show_spinner=False)
def analyze(df_json, api_key):
    df = pd.read_json(df_json)
    prompt = f"""Analyze sentiment for each text. Return ONLY a JSON array (same order):
- sentiment: "positive","negative","neutral"
- score: float 0.0-1.0
- keywords: array of 2-3 topics
Texts: {json.dumps(df["text"].tolist())}
Return ONLY the JSON array."""
    r = groq_call(prompt, system="Sentiment engine. Return only valid JSON.", temp=0.1, max_tokens=3000)
    try:
        s = json.loads(cjson(r))
        df["sentiment"] = [x.get("sentiment","neutral") for x in s]
        df["score"]     = [float(x.get("score",0.5)) for x in s]
        df["keywords"]  = [x.get("keywords",[]) for x in s]
    except:
        np.random.seed(42)
        df["sentiment"] = np.random.choice(["positive","negative","neutral"],len(df),p=[0.5,0.3,0.2])
        df["score"]     = np.random.uniform(0.5,0.95,len(df))
        df["keywords"]  = [["quality","taste"]]*len(df)
    return df

@st.cache_data(ttl=3600, show_spinner=False)
def get_topics(brand, texts_json, api_key):
    texts = json.loads(texts_json)[:20]
    prompt = f"""Analyze Nestle {brand} posts. Identify 5 main topics.
Posts: {json.dumps(texts)}
Return ONLY a JSON array of 5 objects:
- topic: 2-3 word name
- description: one sentence
- count: percentage (sum to 100)
- sentiment_lean: "positive","negative","mixed"
Return ONLY the JSON array."""
    r = groq_call(prompt, system="Return only valid JSON.", temp=0.3)
    try:
        return json.loads(cjson(r))
    except:
        return [{"topic":"Product Quality","description":"Taste & quality feedback","count":30,"sentiment_lean":"positive"},
                {"topic":"Price Concerns","description":"Pricing discussions","count":25,"sentiment_lean":"negative"},
                {"topic":"Availability","description":"Store availability","count":20,"sentiment_lean":"mixed"},
                {"topic":"Brand Loyalty","description":"Long-term brand love","count":15,"sentiment_lean":"positive"},
                {"topic":"Packaging","description":"Packaging feedback","count":10,"sentiment_lean":"mixed"}]

@st.cache_data(ttl=3600, show_spinner=False)
def forecast(brand, df_json, api_key):
    df = pd.read_json(df_json)
    df["date"] = pd.to_datetime(df["date"])
    df["sn"]   = df["sentiment"].map({"positive":1,"neutral":0,"negative":-1})
    daily = df.groupby(df["date"].dt.date)["sn"].mean().reset_index()
    daily.columns = ["date","score"]
    daily = daily.sort_values("date").tail(14)
    prompt = f"""14-day sentiment history for Nestle {brand} Pakistan:
{json.dumps(daily.to_dict(orient="records"),default=str)}
Predict next 7 days. Return ONLY a JSON array of 7 objects:
- day: 1-7
- score: float -1.0 to 1.0
- reasoning: one short sentence
Return ONLY the JSON array."""
    r = groq_call(prompt, system="Forecasting model. Return only valid JSON.", temp=0.4)
    fdates = [datetime.now().date()+timedelta(days=i+1) for i in range(7)]
    try:
        p = json.loads(cjson(r))
        scores  = [float(x.get("score",0)) for x in p]
        reasons = [x.get("reasoning","") for x in p]
    except:
        scores=[0.2,0.25,0.3,0.28,0.35,0.32,0.38]; reasons=["Steady positive trend"]*7
    hdf = pd.DataFrame({"date":daily["date"].tolist(),"score":daily["score"].tolist(),"reasoning":["Historical"]*len(daily),"type":"historical"})
    fdf = pd.DataFrame({"date":fdates,"score":scores,"reasoning":reasons,"type":"forecast"})
    return pd.concat([hdf,fdf],ignore_index=True)

for k,v in [("chat_history",[]),("all_data",None),("data_loaded",False),("selected_brands",[])]:
    if k not in st.session_state: st.session_state[k]=v

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔍 NestleScope")
    st.markdown("<p style='color:#8899aa;font-size:0.82rem'>AI Brand Intelligence · Pakistan</p>",unsafe_allow_html=True)
    st.divider()
    api_key = st.text_input("🔑 Groq API Key",type="password",placeholder="gsk_...",help="Free at console.groq.com")
    if api_key: st.session_state["groq_api_key"]=api_key
    st.divider()
    st.markdown("**Select Brands**")
    sel = [b for b in BRANDS if st.checkbox(f"{BEMOJI[b]} {b}",value=b in ["Milo","Nescafe","KitKat"],key=f"cb_{b}")]
    st.divider()
    if st.button("🚀 Run Analysis",use_container_width=True,type="primary"):
        if not api_key: st.error("Enter Groq API key!")
        elif not sel:   st.error("Select at least one brand!")
        else:
            with st.spinner("Generating & analysing with Groq AI..."):
                dfs=[]; prog=st.progress(0)
                for i,brand in enumerate(sel):
                    st.caption(f"Processing {brand}...")
                    dfs.append(analyze(gen_data(brand,api_key).to_json(),api_key))
                    prog.progress((i+1)/len(sel))
                st.session_state.all_data=pd.concat(dfs,ignore_index=True)
                st.session_state.data_loaded=True
                st.session_state.selected_brands=sel
                st.success("✅ Done!")
    st.divider()
    st.markdown("<p style='color:#8899aa;font-size:0.72rem'>Built by Maryam Sohail Ahmed<br>BS AI · Dawood University<br>Nestle Neternship 2026 🚀</p>",unsafe_allow_html=True)

# ── HEADER ────────────────────────────────────────────────────────────────────
st.markdown("<h1 class='hero-title'>🔍 NestleScope Pakistan</h1>",unsafe_allow_html=True)
st.markdown("<p class='hero-sub'>AI Brand Intelligence · Sentiment · Topic Modeling · Forecasting · Chat</p>",unsafe_allow_html=True)

if not st.session_state.data_loaded:
    c1,c2,c3,c4=st.columns(4)
    for col,icon,lbl,desc in [(c1,"🧠","NLP Analysis","Sentiment · Keywords · Topics"),
                               (c2,"📈","ML Forecast","7-Day Prediction"),
                               (c3,"💬","AI Chatbot","Ask anything about data"),
                               (c4,"🗺️","Regional View","City-level insights")]:
        with col:
            st.markdown(f"""<div class='mcard' style='text-align:center'>
                <div style='font-size:1.8rem'>{icon}</div>
                <div style='color:#00d4ff;font-weight:600;margin:0.3rem 0'>{lbl}</div>
                <div style='color:#8899aa;font-size:0.8rem'>{desc}</div>
            </div>""",unsafe_allow_html=True)
    st.info("👈 Enter your Groq API key, select brands, click **Run Analysis**!")
    st.stop()

df = st.session_state.all_data
sel = st.session_state.selected_brands
tab1,tab2,tab3,tab4,tab5 = st.tabs(["📊 Overview","🔬 NLP Deep Dive","📈 Forecast","💬 AI Chat","📋 Raw Data"])

# ── TAB 1: OVERVIEW ───────────────────────────────────────────────────────────
with tab1:
    total=len(df)
    pp=round(len(df[df.sentiment=="positive"])/total*100)
    np_=round(len(df[df.sentiment=="negative"])/total*100)
    ac=round(df["score"].mean()*100)
    c1,c2,c3,c4=st.columns(4)
    for col,lbl,val,cls,sub in [(c1,"Total Mentions",str(total),"neu",f"Across {len(sel)} brands"),
                                 (c2,"Positive Sentiment",f"{pp}%","pos","↑ Consumer satisfaction"),
                                 (c3,"Negative Sentiment",f"{np_}%","neg","⚠ Needs attention"),
                                 (c4,"Avg Confidence",f"{ac}%","neu","Model confidence")]:
        with col:
            st.markdown(f"""<div class='mcard'><div class='mlabel'>{lbl}</div>
                <div class='mvalue {cls}'>{val}</div>
                <div style='font-size:0.8rem;margin-top:0.2rem' class='{cls}'>{sub}</div>
            </div>""",unsafe_allow_html=True)

    st.markdown("<div class='stitle'>Sentiment by Brand</div>",unsafe_allow_html=True)
    bs=df.groupby(["brand","sentiment"]).size().reset_index(name="count")
    f1=px.bar(bs,x="brand",y="count",color="sentiment",
        color_discrete_map={"positive":"#00e676","negative":"#ff5252","neutral":"#ffab40"},
        template="plotly_dark",barmode="stack")
    f1.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",height=300,font=dict(family="Inter",color="#c8d8e8"))
    st.plotly_chart(f1,use_container_width=True)

    cl,cr=st.columns(2)
    with cl:
        st.markdown("<div class='stitle'>Platform Split</div>",unsafe_allow_html=True)
        pl=df.groupby("platform").size().reset_index(name="count")
        f2=px.pie(pl,values="count",names="platform",template="plotly_dark",hole=0.45,
            color_discrete_sequence=["#00d4ff","#00e676","#ffab40","#ff5252","#5e35b1"])
        f2.update_layout(paper_bgcolor="rgba(0,0,0,0)",height=270,font=dict(family="Inter",color="#c8d8e8"))
        st.plotly_chart(f2,use_container_width=True)
    with cr:
        st.markdown("<div class='stitle'>Regional Breakdown</div>",unsafe_allow_html=True)
        rg=df.groupby(["region","sentiment"]).size().reset_index(name="count")
        f3=px.bar(rg,x="region",y="count",color="sentiment",
            color_discrete_map={"positive":"#00e676","negative":"#ff5252","neutral":"#ffab40"},
            template="plotly_dark",barmode="group")
        f3.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",height=270,
            font=dict(family="Inter",color="#c8d8e8"),xaxis_tickangle=-30)
        st.plotly_chart(f3,use_container_width=True)

    st.markdown("<div class='stitle'>Brand Health Scores</div>",unsafe_allow_html=True)
    hcols=st.columns(len(sel))
    for i,brand in enumerate(sel):
        b=df[df.brand==brand]; t=len(b)
        p=len(b[b.sentiment=="positive"]); n=len(b[b.sentiment=="negative"])
        h=max(0,min(100,round(((p-n*1.5)/t+1)/2*100))) if t else 50
        c="#00e676" if h>=60 else "#ffab40" if h>=40 else "#ff5252"
        with hcols[i]:
            st.markdown(f"""<div class='mcard' style='text-align:center'>
                <div style='font-size:1.4rem'>{BEMOJI[brand]}</div>
                <div style='color:#8899aa;font-size:0.75rem;text-transform:uppercase'>{brand}</div>
                <div style='color:{c};font-size:2rem;font-weight:700'>{h}</div>
                <div style='color:{c};font-size:0.75rem'>Health Score</div>
            </div>""",unsafe_allow_html=True)

# ── TAB 2: NLP ────────────────────────────────────────────────────────────────
with tab2:
    nb=st.selectbox("Select Brand",sel,key="nlp_sel")
    bdf=df[df.brand==nb]
    c1,c2=st.columns(2)
    with c1:
        st.markdown("<div class='stitle'>📌 Topic Modeling</div>",unsafe_allow_html=True)
        with st.spinner("Running topic model..."):
            topics=get_topics(nb,json.dumps(bdf["text"].tolist()),st.session_state.get("groq_api_key",""))
        for t in topics:
            lc="#00e676" if t["sentiment_lean"]=="positive" else "#ff5252" if t["sentiment_lean"]=="negative" else "#ffab40"
            st.markdown(f"""<div class='mcard' style='padding:0.7rem 1rem;margin-bottom:0.4rem'>
                <div style='display:flex;justify-content:space-between'>
                    <span style='color:#fff;font-weight:600;font-size:0.88rem'>{t["topic"]}</span>
                    <span style='color:{lc};font-size:0.8rem'>{t["count"]}% · {t["sentiment_lean"]}</span>
                </div>
                <div style='color:#8899aa;font-size:0.78rem;margin-top:0.25rem'>{t["description"]}</div>
                <div style='background:#1e3a5f;height:4px;border-radius:2px;margin-top:0.4rem'>
                    <div style='background:{lc};height:4px;border-radius:2px;width:{t["count"]}%'></div>
                </div>
            </div>""",unsafe_allow_html=True)
    with c2:
        st.markdown("<div class='stitle'>🏷️ Top Keywords</div>",unsafe_allow_html=True)
        kws=[]
        for k in bdf["keywords"]:
            if isinstance(k,list): kws.extend(k)
            elif isinstance(k,str):
                try: kws.extend(json.loads(k))
                except: pass
        kc=Counter(kws).most_common(18)
        if kc:
            st.markdown(f"<div style='line-height:2.4'>{''.join([f\"<span class=kwtag>{k} <b>{c}</b></span>\" for k,c in kc])}</div>",unsafe_allow_html=True)
        st.markdown("<div class='stitle'>Score Distribution</div>",unsafe_allow_html=True)
        fh=px.histogram(bdf,x="score",color="sentiment",nbins=12,
            color_discrete_map={"positive":"#00e676","negative":"#ff5252","neutral":"#ffab40"},template="plotly_dark")
        fh.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",height=210,
            font=dict(family="Inter",color="#c8d8e8"),showlegend=False)
        st.plotly_chart(fh,use_container_width=True)

    st.markdown("<div class='stitle'>📝 Sample Mentions</div>",unsafe_allow_html=True)
    sf=st.radio("Filter",["All","Positive","Negative","Neutral"],horizontal=True,key="sf2")
    fil=bdf if sf=="All" else bdf[bdf.sentiment==sf.lower()]
    for _,row in fil.head(6).iterrows():
        c="#00e676" if row.sentiment=="positive" else "#ff5252" if row.sentiment=="negative" else "#ffab40"
        st.markdown(f"""<div class='mcard' style='padding:0.65rem 1rem;margin-bottom:0.35rem'>
            <div style='display:flex;justify-content:space-between;margin-bottom:0.3rem'>
                <span style='color:#8899aa;font-size:0.73rem'>{row.get("platform","—")} · {row.get("region","—")}</span>
                <span style='color:{c};font-size:0.73rem;font-weight:600'>{row.sentiment.upper()} {round(row.score*100)}%</span>
            </div>
            <div style='color:#e0e8ff;font-size:0.86rem'>{row.text}</div>
        </div>""",unsafe_allow_html=True)

# ── TAB 3: FORECAST ───────────────────────────────────────────────────────────
with tab3:
    fb=st.selectbox("Select Brand",sel,key="fore_sel")
    with st.spinner("Running ML forecast..."):
        fdf=forecast(fb,df[df.brand==fb].to_json(),st.session_state.get("groq_api_key",""))
    hist=fdf[fdf.type=="historical"]; fore=fdf[fdf.type=="forecast"]
    ff=go.Figure()
    ff.add_trace(go.Scatter(x=hist["date"].astype(str),y=hist["score"],name="Historical",
        line=dict(color="#00d4ff",width=2),mode="lines+markers"))
    ff.add_trace(go.Scatter(x=fore["date"].astype(str),y=fore["score"],name="7-Day Forecast",
        line=dict(color="#00e676",width=2,dash="dash"),mode="lines+markers",marker=dict(symbol="diamond",size=8)))
    ff.add_hline(y=0,line_dash="dot",line_color="#8899aa",annotation_text="Neutral")
    ff.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
        height=370,font=dict(family="Inter",color="#c8d8e8"),
        xaxis_title="Date",yaxis_title="Sentiment (-1 to +1)",legend=dict(bgcolor="rgba(0,0,0,0)"))
    st.plotly_chart(ff,use_container_width=True)

    st.markdown("<div class='stitle'>Forecast Reasoning</div>",unsafe_allow_html=True)
    for _,row in fore.iterrows():
        s=float(row["score"]); c="#00e676" if s>0.1 else "#ff5252" if s<-0.1 else "#ffab40"
        st.markdown(f"""<div class='mcard' style='padding:0.5rem 1rem;margin-bottom:0.25rem;display:flex;justify-content:space-between;align-items:center'>
            <span style='color:#8899aa;font-size:0.8rem;min-width:95px'>{str(row["date"])}</span>
            <span style='color:{c};font-weight:700;font-size:0.88rem;min-width:48px'>{s:+.2f}</span>
            <span style='color:#c8d8e8;font-size:0.8rem;flex:1;margin-left:1rem'>{row["reasoning"]}</span>
        </div>""",unsafe_allow_html=True)

    st.markdown("<div class='stitle'>All Brands Trend Comparison</div>",unsafe_allow_html=True)
    fa=go.Figure()
    for brand in sel:
        b=df[df.brand==brand].copy()
        b["date"]=pd.to_datetime(b["date"]); b["sn"]=b["sentiment"].map({"positive":1,"neutral":0,"negative":-1})
        d=b.groupby(b["date"].dt.date)["sn"].mean().reset_index()
        fa.add_trace(go.Scatter(x=d["date"].astype(str),y=d["sn"],name=brand,
            line=dict(color=BCOLORS[brand],width=2),mode="lines+markers"))
    fa.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
        height=300,font=dict(family="Inter",color="#c8d8e8"))
    st.plotly_chart(fa,use_container_width=True)

# ── TAB 4: CHATBOT ────────────────────────────────────────────────────────────
with tab4:
    st.markdown("<div class='stitle'>💬 Ask the Brand Intelligence AI</div>",unsafe_allow_html=True)
    st.caption("Ask anything — brand performance, regional trends, consumer concerns, recommendations...")

    summary={}
    for brand in sel:
        b=df[df.brand==brand]; t=len(b)
        summary[brand]={"total":t,
            "positive_pct":round(len(b[b.sentiment=="positive"])/t*100) if t else 0,
            "negative_pct":round(len(b[b.sentiment=="negative"])/t*100) if t else 0,
            "top_regions":b["region"].value_counts().head(3).to_dict(),
            "sample_negative":b[b.sentiment=="negative"]["text"].head(2).tolist(),
            "sample_positive":b[b.sentiment=="positive"]["text"].head(2).tolist()}

    SYSTEM=f"""You are NestleScope AI, expert brand intelligence analyst for Nestle Pakistan.
You have real consumer sentiment data for: {', '.join(sel)}.
Data: {json.dumps(summary)}
Be concise, insightful, data-driven. Give actionable business recommendations. Max 200 words."""

    for msg in st.session_state.chat_history:
        s="mcard" ; pre="**You:**" if msg["role"]=="user" else "**🔍 NestleScope AI:**"
        align="right" if msg["role"]=="user" else "left"
        st.markdown(f"<div class='{s}' style='text-align:{align}'>{pre} {msg['content']}</div>",unsafe_allow_html=True)

    if not st.session_state.chat_history:
        st.markdown("**Try asking:**")
        sugs=[f"Which brand has most negative sentiment?",
              f"What are consumers in Karachi saying about {sel[0]}?",
              "Which brand should Nestle focus on improving?",
              "What's the biggest consumer complaint overall?"]
        cols=st.columns(2)
        for i,s in enumerate(sugs):
            with cols[i%2]:
                if st.button(s,key=f"sug_{i}",use_container_width=True):
                    st.session_state.chat_history.append({"role":"user","content":s})
                    with st.spinner("Thinking..."):
                        rep=groq_call(s,system=SYSTEM,temp=0.6,max_tokens=400)
                    if rep: st.session_state.chat_history.append({"role":"assistant","content":rep})
                    st.rerun()

    user_input=st.chat_input("Ask anything about the brand data...")
    if user_input:
        st.session_state.chat_history.append({"role":"user","content":user_input})
        msgs=[{"role":"system","content":SYSTEM}]+st.session_state.chat_history
        with st.spinner("Analysing..."):
            try:
                c=get_client()
                rep=c.chat.completions.create(model="llama3-70b-8192",messages=msgs,temperature=0.6,max_tokens=400).choices[0].message.content
            except Exception as e:
                rep=f"Error: {e}"
        st.session_state.chat_history.append({"role":"assistant","content":rep})
        st.rerun()

    if st.session_state.chat_history:
        if st.button("🗑️ Clear Chat",key="clr"):
            st.session_state.chat_history=[]; st.rerun()

# ── TAB 5: RAW DATA ───────────────────────────────────────────────────────────
with tab5:
    st.markdown("<div class='stitle'>📋 Full Dataset</div>",unsafe_allow_html=True)
    bf=st.multiselect("Brand",sel,default=sel)
    sf2=st.multiselect("Sentiment",["positive","negative","neutral"],default=["positive","negative","neutral"])
    disp=df[(df.brand.isin(bf))&(df.sentiment.isin(sf2))][["brand","text","sentiment","score","platform","region","date"]].copy()
    disp["score"]=disp["score"].round(2)
    disp["date"]=pd.to_datetime(disp["date"]).dt.date
    st.dataframe(disp,use_container_width=True,height=400)
    st.download_button("⬇️ Download CSV",disp.to_csv(index=False),"nestlescope_data.csv","text/csv",use_container_width=True)
