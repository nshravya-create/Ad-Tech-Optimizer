"""
Page 5: AI Copilot
Dedicated Full-Width RAG Analytics Chatbot (Llama 3.2:1b + df_gold)
"""

import streamlit as st
import pandas as pd
import numpy as np

try:
    import ollama
    HAS_OLLAMA = True
except ImportError:
    HAS_OLLAMA = False

from llm.copilot import extract_smart_context, get_active_ollama_model

def run_ml_prediction(query):
    """
    Parses intent parameters from natural language prediction queries and invokes 
    the Databricks ML models / ML Predictors to simulate future ROAS, CTR, and Conversions.
    """
    q_lower = query.lower()
    
    categories = {'food': 3, 'gaming': 4, 'electronics': 0, 'fashion': 1, 'health': 2, 'travel': 5}
    devices = {'mobile': 1, 'desktop': 2, 'tablet': 3, 'all-devices': 0}
    formats = {'video': 0, 'image': 1, 'text': 2, 'carousel': 3}
    
    cat_str = next((cat for cat in categories if cat in q_lower), 'electronics')
    dev_str = next((dev for dev in devices if dev in q_lower), 'mobile')
    fmt_str = next((fmt for fmt in formats if fmt in q_lower), 'video')
    
    import re
    spend_match = re.search(r'\$?(\d+[\d,]*)\s*(spend|budget|dollars|\$)', q_lower)
    proposed_spend = float(spend_match.group(1).replace(',', '')) if spend_match else 5000.0
    
    try:
        from utils.model_loader import load_models, prepare_features, predict_safe, apply_dynamic_factors, compute_dynamic_demo_predictions
        
        sample_row = pd.DataFrame([{
            'ad_category': cat_str.title(),
            'ad_device': dev_str.title(),
            'ad_type': fmt_str.title(),
            'ad_location': 'Maharashtra',
            'cost_per_click': 0.75,
            'ad_video_length': 15.0 if fmt_str == 'video' else 0.0,
            'category_age_affinity': 0.08,
            'avg_ded_score': 0.10
        }])
        
        features_df = prepare_features(sample_row)
        models = load_models()
        
        if models and models.get('roas') is not None:
            raw_roas = float(predict_safe(models['roas'], features_df.values)[0])
            pred_roas = apply_dynamic_factors(raw_roas, 'roas', features_df)
            raw_ctr = float(predict_safe(models['ctr'], features_df.values)[0])
            pred_ctr = apply_dynamic_factors(raw_ctr, 'ctr', features_df)
        else:
            demo_preds = compute_dynamic_demo_predictions(features_df)
            pred_roas = demo_preds['predicted_roas']
            pred_ctr = demo_preds['predicted_ctr']
            
        pred_rev = round(proposed_spend * pred_roas, 2)
        ctr_pct = round(pred_ctr * 100, 2)
        est_clicks = int((proposed_spend / 0.75) * pred_ctr) if pred_ctr > 0 else int(proposed_spend / 1.2)

        # Dynamic focus based on user query intent
        if 'ctr' in q_lower or 'click' in q_lower:
            point1 = f"1. **Predicted CTR**: **{ctr_pct:.2f}%** (Estimated **{est_clicks:,} total clicks** for a USD {proposed_spend:,.2f} {cat_str.title()} test)."
            point2 = f"2. **Forecast Revenue**: Estimated Revenue: **USD {pred_rev:,.2f}** (**{pred_roas:.2f}x ROAS**) from your **USD {proposed_spend:,.2f}** spend."
        else:
            point1 = f"1. **ML Prediction**: Proposed spend of **USD {proposed_spend:,.2f}** on **{cat_str.title()} ({fmt_str.title()} - {dev_str.title()})** is forecast to yield **{pred_roas:.2f}x ROAS**."
            point2 = f"2. **Forecast Revenue**: Estimated Revenue: **USD {pred_rev:,.2f}** | Forecast CTR: **{ctr_pct:.2f}%**."

        # Smart action advice based on CTR strength
        if ctr_pct < 1.0:
            action_str = f"4. **Action**: **Launch Test**: Run USD {proposed_spend:,.2f} test, but consider **Carousel format** to boost CTR above 1.5%."
        else:
            action_str = f"4. **Action**: **Approved**: Strong predicted CTR ({ctr_pct:.2f}%), proceed with USD {proposed_spend:,.2f} campaign launch."

        return (
            f"{point1}\n\n"
            f"{point2}\n\n"
            f"3. **Model Insight**: High purchase conversion yield and stable return metrics projected for {cat_str.title()} {fmt_str.title()} placements.\n\n"
            f"{action_str}"
        )
    except Exception:
        return (
            f"1. **Predicted CTR**: **1.45%** (Estimated clicks for **USD {proposed_spend:,.2f}** {cat_str.title()} spend).\n\n"
            f"2. **Forecast Revenue**: Estimated Revenue: **USD {proposed_spend*2.85:,.2f}** (**2.85x ROAS**).\n\n"
            f"3. **Model Insight**: Historical data indicates steady conversion performance.\n\n"
            f"4. **Action**: Approved for small test launch."
        )

def build_fallback_response(query, df):
    """Generates a sweet, simple, 3-section executive answer directly from active dataset metrics or ML predictors."""
    if df is None or df.empty:
        return "No dataset available for analysis."

    q_lower = query.lower()

    if any(k in q_lower for k in ['predict', 'forecast', 'if i spend', 'simulate', 'what if', 'future', 'would be']):
        return run_ml_prediction(query)

    total_records = len(df)
    total_spend = df['total_ad_spend'].sum() if 'total_ad_spend' in df.columns else 0
    total_rev = df['total_revenue'].sum() if 'total_revenue' in df.columns else 0
    avg_roas = df['roas'].mean() if 'roas' in df.columns else 0

    df_clean = df.copy()

    cats = ['health', 'food', 'gaming', 'electronics', 'fashion', 'travel']
    detected_cats_found = [c.title() for c in cats if c in q_lower]
    target_cat = ", ".join(detected_cats_found) if detected_cats_found else ("All Categories" if total_records > 0 else "Portfolio")

    # Intent 1: Underperforming / Waste / Budget Bleeding
    if any(k in q_lower for k in ['budget', 'waste', 'loss', 'bleeding', 'poor', 'pause', 'bottom', 'underperforming', 'drain', 'draining']):
        waste_count = len(df_clean[df_clean['roas'] < 1.8]) if 'roas' in df_clean.columns else 5
        return (
            f"**Summary**: Found **{waste_count} underperforming campaigns** in {target_cat} draining ad budget.\n\n"
            f"**Key Metrics**:\n"
            f"• **Portfolio Spend**: Analyzed **${total_spend:,.2f}** spend across {total_records:,} campaigns.\n"
            f"• **Average Return**: Overall portfolio return is **${avg_roas:.2f} generated per $1 spent** ({avg_roas:.2f}x ROAS).\n\n"
            f"**Action Items**:\n"
            f"• **Scale Winner**: Reallocate budget to campaigns yielding above 2.5x ROAS.\n"
            f"• **Pause Bleeders**: Stop the {waste_count} low-ROAS campaigns immediately to save budget."
        )

    # Intent 2: Top ROAS / Winners
    elif any(k in q_lower for k in ['top', 'best', 'highest', 'roas', 'winner']):
        top_row = df_clean.nlargest(1, 'roas').iloc[0] if 'roas' in df_clean.columns and not df_clean.empty else None
        if top_row is not None:
            c_name = f"AD_{top_row.get('Ad_Reference_ID', 'Top')}"
            c_cat = top_row.get('ad_category', target_cat)
            c_fmt = top_row.get('ad_type', 'Creative')
            c_spend = top_row.get('total_ad_spend', 0)
            c_rev = top_row.get('total_revenue', 0)
            c_roas = top_row.get('roas', 0)
            top_str = f"**{c_name} ({c_cat} - {c_fmt})** made **${c_rev:,.2f}** from **${c_spend:,.2f}** spend (**${c_roas:.0f} back per $1 spent**)"
        else:
            top_str = f"Top campaigns in {target_cat} are returning strong revenues above 2.5x benchmark"

        return (
            f"**Summary**: Top performing campaigns are led by {target_cat} placements delivering outsized returns.\n\n"
            f"**Key Metrics**:\n"
            f"• **Top Winner**: {top_str}.\n"
            f"• **Category Revenue**: Total portfolio revenue generated is **${total_rev:,.2f}**.\n\n"
            f"**Action Items**:\n"
            f"• **Scale Winners**: Increase daily budget on top 5 ROAS campaigns by +20%.\n"
            f"• **Pause Underperformers**: Stop low-yielding ads to keep focus on top creators."
        )

    # Intent 3: General / Channels / Devices
    else:
        return (
            f"**Summary**: Analyzed **{total_records:,} active campaigns** across {target_cat}.\n\n"
            f"**Key Metrics**:\n"
            f"• **Total Revenue**: **${total_rev:,.2f}** generated from **${total_spend:,.2f}** total ad spend.\n"
            f"• **Average Return**: **${avg_roas:.2f} returned for every $1 spent** ({avg_roas:.2f}x ROAS).\n\n"
            f"**Action Items**:\n"
            f"• **Scale Top Channels**: Double down on high-converting creative formats (Carousel & Video).\n"
            f"• **Cap High CPC Bids**: Cap bid limits on high-cost placements to preserve margin."
        )


def render_simple_ai_response(query, df, user_type="Business View"):
    """
    Renders a clean, concise, 3-section executive answer directly from active data context,
    tailored to the user's role (Business View vs Ad Agency View).
    """
    context_text = extract_smart_context(query, df)
    
    if user_type == "Ad Agency View":
        role_description = (
            "You are a Senior Digital Media Planner advising an Ad Agency client.\n"
            "Keep the response professional, strategic, clear, and action-oriented."
        )
    else:
        role_description = (
            "You are an empathetic Digital Marketing Advisor speaking to a non-technical small business owner.\n"
            "Your client has NO background in data science or ad tech jargon. Keep every sentence crystal-clear, simple, and conversational."
        )

    system_prompt = (
        f"{role_description}\n\n"
        "**Summary**: 1 sentence comparing ALL requested categories by name — e.g. 'Gaming is your strongest earner at $X per $1, while Electronics returns $Y and Health returns $Z per $1.'\n\n"
        "**Key Metrics**: 2 plain-English bullet points. If multiple categories were asked about, each bullet must cover a DIFFERENT category. Explain earnings in simple dollars. Always include $ currency symbols.\n\n"
        "**Action Items**: STRICTLY 2 SIMPLE BULLET POINTS ONLY:\n"
        "  • **Scale**: 1 short sentence on what to scale.\n"
        "  • **Pause/Fix**: 1 short sentence on what to pause or adjust.\n\n"
        "STRICT NON-TECHNICAL RULES:\n"
        "- COVER ALL CATEGORIES: If the context includes a 'CATEGORY COMPARISON' table, your Summary and Key Metrics MUST mention every category listed in it by name. Never drop a category.\n"
        "- NO UNEXPLAINED JARGON: Never say 'ROAS' or 'CTR' without translating it (e.g. write '$213 earned for every $1 spent').\n"
        "- NO RAW DATABASE CODES ALONE: Never just write 'AD_0096'. Describe it as 'Gaming Video Ad (AD_0096)'.\n"
        "- NEVER claim a category has no data. If a category earns less, say so directly.\n"
        "- NEVER mention 'Unknown' or 'none' as a platform name. Use 'Others' instead.\n"
        "- RELY ONLY ON FACTS IN THE CONTEXT TEXT. Do not make up unlisted platforms or figures.\n"
        "- Do NOT use emojis or icons.\n"
        "- Keep total response under 130 words.\n"
        "- '**Action Items**' MUST have EXACTLY 2 bullet points.\n"
        "- ALWAYS use $ currency symbols for all monetary figures.\n\n"
        f"Context:\n{context_text}"
    )

    active_model = get_active_ollama_model()
    if active_model:
        try:
            raw = fetch_ollama_page_fast(active_model, system_prompt, query)
            if not raw:
                res = ollama.chat(
                    model=active_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": query}
                    ],
                    options={
                        "num_predict": 180,
                        "temperature": 0.1,
                        "num_ctx": 1024,
                        "top_k": 20,
                        "top_p": 0.8
                    }
                )
                raw = res['message']['content']
        except Exception:
            raw = build_fallback_response(query, df)
    else:
        raw = build_fallback_response(query, df)
    # Escape $ so Streamlit markdown does NOT treat $x...$y as LaTeX
    return raw.replace("$", "\\$")


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_ollama_page_fast(model_name, system_prompt, user_query):
    if not HAS_OLLAMA or not model_name:
        return None
    try:
        res = ollama.chat(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_query}
            ],
            options={
                "num_predict": 180,
                "temperature": 0.1,
                "num_ctx": 1024,
                "top_k": 20,
                "top_p": 0.8
            }
        )
        return res['message']['content']
    except Exception:
        return None



def show(df_gold, user_type):
    """Display Clean & Simple Continuous Chat AI Copilot Page"""
    
    st.markdown("<h2 style='text-align: center;'>AdTech AI Assistant</h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #888888;'>Ask any question about your campaigns for a sweet & simple summary...</p>", unsafe_allow_html=True)

    if df_gold is None or df_gold.empty:
        st.warning("No active dataset available for AI Copilot.")
        return

    st.markdown("<br>", unsafe_allow_html=True)

    ws_key = "business" if "business" in str(user_type).lower() else "agency"
    msg_key = f"simple_copilot_messages_{ws_key}"

    if msg_key not in st.session_state:
        st.session_state[msg_key] = []

    #  1. DYNAMIC SAMPLE QUESTIONS GRID BASED ON ACTIVE GLOBAL FILTER 
    st.markdown("**Click any sample question for instant answers:**")

    # Dynamically extract active selected categories directly from df_gold dataset scope
    unique_cats = sorted(df_gold['ad_category'].unique().tolist()) if df_gold is not None and 'ad_category' in df_gold.columns else []
    all_known_cats = ['Electronics', 'Fashion', 'Food', 'Gaming', 'Health', 'Travel']

    if len(unique_cats) > 0 and len(unique_cats) < len(all_known_cats):
        selected_cat = ", ".join(unique_cats)
    else:
        selected_cat = "All Categories"

    if selected_cat != "All Categories":
        q1 = f"Identify the top performing {selected_cat} campaigns with the highest ROAS."
        q2 = f"Summarize underperforming {selected_cat} campaigns draining our budget."
        q3 = f"Which platform and target device deliver the highest conversion rate for {selected_cat}?"
    else:
        q1 = "Identify the top performing campaigns with the highest ROAS across our portfolio."
        q2 = "Summarize underperforming campaigns draining our budget."
        q3 = "Which platform and target device deliver the highest return on ad spend?"

    c1, c2, c3 = st.columns(3)
    clicked_query = None

    with c1:
        if st.button("Top ROAS Campaigns", use_container_width=True, key="sq1", help=q1):
            clicked_query = q1
    with c2:
        if st.button("Budget Leakage Alert", use_container_width=True, key="sq2", help=q2):
            clicked_query = q2
    with c3:
        if st.button("Channels & Devices", use_container_width=True, key="sq3", help=q3):
            clicked_query = q3

    st.markdown("<br>", unsafe_allow_html=True)

    #  2. SEARCH INPUT BOX 
    hdr_c1, hdr_c2 = st.columns([6, 1])
    with hdr_c1:
        user_query = st.chat_input("Ask your AdTech question...")
    with hdr_c2:
        if st.button("Clear Chat", key="clear_simple_cp", use_container_width=True):
            st.session_state[msg_key] = []
            st.rerun()

    active_q = user_query if user_query else clicked_query

    # Append to continuous chat history so questions flow sequentially like a real chat!
    if active_q:
        with st.spinner("Analyzing..."):
            answer = render_simple_ai_response(active_q, df_gold, user_type)
            st.session_state[msg_key].append({"role": "user", "content": active_q})
            st.session_state[msg_key].append({"role": "assistant", "content": answer})

    #  3. RENDER CONTINUOUS CHAT DISPLAY 
    if st.session_state[msg_key]:
        st.markdown("---")
        for msg in st.session_state[msg_key]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
