# Ad-Tech Optimizer Dashboard

A Streamlit web application featuring dual workspaces for executive financial tracking, interactive machine learning predictions, and an offline AI Copilot powered by Qwen 2.5 (3B).

---

## Workspaces

1. Business Owner View :

   - High-level portfolio financial metrics: Total Spend ($), Total Revenue ($), Portfolio ROAS (x), and Profit Margin (%).
   - Highlights Portfolio ROAS in Green when `≥ 2.0x`.
   - Plain-English dollar summaries powered by local AI.

2. Ad Agency View :

   - Scenario simulator with 8 parameter controls: Category, Creative Format, Target Device, Location, Max Bid Cap (CPC), Video Duration, Audience Age Affinity, and Quality Risk Score.
   - 3-Tier Campaign Approval Alerts:
     - Approve Campaign (High Performance) : `ROAS ≥ 3.10x` (High Performance Classifier `Class 1`)
     - Approve with Caution (Moderate Performance) : `2.75x ≤ ROAS < 3.10x`
     - Hold Campaign (Underperforming) : `ROAS < 2.75x` (High Performance Classifier `Class 0`)

---

## Application Pages (`pages/`)

- Page 1: Executive Home (`pages/_01_dashboard_home.py`) : Live KPIs and Revenue (Indigo `#6366F1`) vs Spend (Amber `#F59E0B`) trend charts.
- Page 2: ML Predictions (`pages/_02_predictions.py`) : Interactive scenario simulator producing predicted ROAS, CTR, Conversion Rate, and High Performance approval status boxes.
- Page 3: Performance Insights (`pages/_03_performance_insights.py`) : Multi-channel breakdowns (`google`, `facebook`, `instagram`, `others`), device split, and age demographic heatmaps.
- Page 4: Recommendations (`pages/_04_recommendations.py`) : Automated rules to Scale (+20% budget), Maintain, or Pause campaigns, with a budget reallocation simulator.
- Page 5: AI Copilot (`pages/_05_ai_copilot.py`) : Conversational assistant powered by local LLM.

---

## Local GenAI Copilot (Qwen 2.5 3B)

- Offline Inference: Powered by local Ollama running Qwen 2.5 (3B) on CPU/GPU.
- Data Privacy: Financial spend metrics stay local with zero cloud API costs.
- Caching: `@st.cache_data(ttl=1800)` caches LLM responses for repeat queries delivering 0ms lookup.
- Context RAG & Prompting: `extract_smart_context()` feeds actual dataset figures into prompt context, maps untracked platform names to `'Others'`, and formats answers into 1 Summary sentence, 2 Key Metric bullets, and 2 Action Items (`Scale` vs `Pause/Fix`).

---

## How to Run


# Install dependencies

pip install -r requirements.txt

# Run local Ollama model

ollama run qwen2.5:3b

# Run Streamlit dashboard

python -m streamlit run app.py
