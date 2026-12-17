# 🔍 NestleScope Pakistan
### AI-Powered Brand Intelligence Platform

> Built by **Maryam Sohail Ahmed** · BS Artificial Intelligence · Dawood University of Engineering & Technology

---

## 🚀 What It Does

NestleScope is a full-stack AI brand intelligence dashboard that monitors and analyzes what Pakistani consumers are saying about Nestle brands (Milo, Nescafe, KitKat, Maggi, Nestea, Polo).

| Feature | Description |
|---|---|
| 🧠 **NLP Sentiment Analysis** | Classifies consumer posts as positive, negative, or neutral using Groq LLaMA3 |
| 📌 **Topic Modeling** | Identifies top 5 consumer themes per brand (quality, price, availability, etc.) |
| 🏷️ **Keyword Extraction** | Extracts key topics from consumer mentions |
| 📈 **ML Forecasting** | Predicts 7-day sentiment trend per brand with reasoning |
| 💬 **AI Chatbot** | Ask anything about the data — get actionable business insights |
| 🗺️ **Regional Analysis** | City-level sentiment breakdown (Karachi, Lahore, Islamabad, etc.) |
| 📊 **Brand Health Score** | Composite score per brand based on sentiment ratio |

---

## 🛠️ Tech Stack

- **Frontend & App:** Streamlit
- **AI / LLM:** Groq API (LLaMA3-70B)
- **NLP:** Groq-powered sentiment analysis + topic modeling + keyword extraction
- **Forecasting:** Groq-powered 7-day ML sentiment prediction
- **Data:** Groq-generated realistic Pakistani consumer data
- **Visualizations:** Plotly
- **Data Processing:** Pandas, NumPy

---

## ⚙️ How to Run Locally

### 1. Clone the repo
```bash
git clone https://github.com/maryamsohail32/nestlescope-pakistan.git
cd nestlescope-pakistan
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Get a free Groq API key
- Go to [console.groq.com](https://console.groq.com)
- Sign up for free
- Create an API key (starts with `gsk_`)

### 4. Run the app
```bash
streamlit run app.py
```

### 5. Use the app
- Paste your Groq API key in the sidebar
- Select brands to analyze
- Click **Run Analysis**
- Explore all 5 tabs!

---

## ☁️ Deploy on Streamlit Cloud (Free)

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app**
4. Select your repo → `app.py`
5. Click **Deploy**
6. Enter your Groq API key in the sidebar when the app loads

> ✅ No secrets needed in deployment — the API key is entered by the user in the UI

---

## 📁 Project Structure

```
nestlescope-pakistan/
│
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## 💡 Key Design Decisions

- **Groq for everything** — data generation, sentiment analysis, topic modeling, forecasting, and chat all run through Groq's LLaMA3-70B for speed and consistency
- **Cached results** — `@st.cache_data` prevents redundant API calls during the session
- **Fallback data** — if Groq fails, the app falls back to realistic dummy data so it never crashes
- **No secrets stored** — API key is entered at runtime, safe for public deployment

---

## 🎯 Why This Project

Pakistan's FMCG market is one of the most competitive in South Asia. Nestle brands like Milo and Nescafe face constant consumer feedback across Twitter, Facebook, Daraz, and Google Reviews — but that data is rarely analyzed in real time.

NestleScope demonstrates how AI can turn unstructured consumer voice into actionable brand intelligence — helping teams prioritize improvements, track sentiment shifts, and understand regional differences in consumer behavior.

---

*Built as part of the Nestle Neternship 2026 application — demonstrating applied AI/ML skills in a real FMCG business context.*
