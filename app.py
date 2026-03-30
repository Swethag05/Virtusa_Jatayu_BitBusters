"""
FTTP Network Build Cost Estimation Platform
Streamlit Frontend UI — Redesigned v2
"""

import os
import sys
import json
import math
import time
import requests
import streamlit as st
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ── Config ─────────────────────────────────────────────────────────────────────
API_URL = os.environ.get("API_URL", "http://localhost:8000")
st.set_page_config(
    page_title="FTTP AI Cost Estimator",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 20px 30px; border-radius: 12px; margin-bottom: 20px;
        color: white;
    }
    .metric-card {
        background: white; border-radius: 10px; padding: 16px 20px;
        border-left: 5px solid #0f3460; box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        margin-bottom: 12px;
    }
    .cost-highlight {
        font-size: 2.2em; font-weight: 800; color: #0f3460;
    }
    .qa-pass { color: #28a745; font-weight: bold; }
    .qa-fail { color: #dc3545; font-weight: bold; }
    .agent-step {
        background: #f8f9fa; border-radius: 8px; padding: 10px 14px;
        border-left: 4px solid #17a2b8; margin: 6px 0; font-size: 13px;
    }
    .explanation-box {
        background: #f0f4ff; border-radius: 10px; padding: 18px;
        border: 1px solid #c5d3f7; line-height: 1.7;
    }
    .stButton > button {
        background: linear-gradient(135deg, #0f3460, #16213e);
        color: white; font-weight: 700; border: none;
        padding: 0.6em 2em; border-radius: 8px; font-size: 1.05em;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #e94560, #0f3460);
        transform: translateY(-1px); box-shadow: 0 4px 12px rgba(0,0,0,0.2);
    }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1 style="margin:0;font-size:1.9em;">📡 FTTP Network Build Cost Estimator</h1>
    <p style="margin:6px 0 0 0;opacity:0.85;font-size:0.95em;">
        Agentic AI Platform · Machine Learning · GIS Planning · Telecom Intelligence
    </p>
</div>
""", unsafe_allow_html=True)


# ── Sidebar: API Status ────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/fiber-optic.png", width=70)
    st.markdown("### ⚙️ System Status")

    try:
        health = requests.get(f"{API_URL}/health", timeout=3).json()
        st.success(f"✅ API Online")
        model_ready = health.get("model_ready", False)
        if model_ready:
            st.success("🤖 ML Model Ready")
        else:
            st.warning("⚠️ Model not trained")
            if st.button("🚀 Train Model Now"):
                with st.spinner("Training..."):
                    r = requests.post(f"{API_URL}/train-model",
                                      json={"n_samples": 2000, "force_retrain": True}, timeout=10)
                    st.info(r.json().get("message", "Training started"))
    except Exception:
        st.error("❌ API Offline. Start backend: `uvicorn backend.main:app --reload`")
        model_ready = False

    st.divider()
    st.markdown("### 🗺️ Default Node Location")
    node_lat = st.number_input("Node Latitude", value=28.65, format="%.4f")
    node_lon = st.number_input("Node Longitude", value=77.05, format="%.4f")

    st.divider()
    st.markdown("### 📖 Agent Pipeline")
    for step in [
        "1️⃣ DataRetrieval Agent",
        "2️⃣ CostEstimation Agent",
        "3️⃣ QA Validation Agent",
        "4️⃣ Explanation Agent",
    ]:
        st.markdown(f'<div class="agent-step">{step}</div>', unsafe_allow_html=True)


# ── Main Layout ────────────────────────────────────────────────────────────────
left_col, right_col = st.columns([1, 1.6], gap="large")

with left_col:
    st.markdown("### 📋 Site Input Form")

    with st.form("estimation_form"):
        c1, c2 = st.columns(2)
        site_id = c1.text_input("Site ID", value="S104")
        region = c2.selectbox("Region", [
            "Urban-Core", "Suburban", "North", "South", "East", "West", "Central", "Rural"
        ])

        c3, c4 = st.columns(2)
        lat = c3.number_input("Latitude", value=28.7041, format="%.4f")
        lon = c4.number_input("Longitude", value=77.1025, format="%.4f")

        c5, c6 = st.columns(2)
        premises_count = c5.number_input("Premises Count", min_value=1, max_value=5000, value=200)
        distance_to_node = c6.number_input("Distance to Node (m)", min_value=0, value=1500)

        c7, c8 = st.columns(2)
        road_type = c7.selectbox("Road Type", [
            "Residential", "A-Road", "B-Road", "Urban-Street", "Rural-Track", "Motorway"
        ])
        trenching_type = c8.selectbox("Trenching Type", [
            "Open-Cut", "Micro-Trenching", "Directional-Drilling", "Ploughing", "Existing-Duct"
        ])

        c9, c10 = st.columns(2)
        terrain = c9.selectbox("Terrain", ["Flat", "Suburban", "Urban", "Hilly", "Rock"])
        duct_available = c10.checkbox("Duct Available", value=False)

        fibre_length = st.number_input(
            "Fibre Length km (optional — auto-calculated from coords if blank)",
            min_value=0.0, max_value=50.0, value=0.0, step=0.01, format="%.3f"
        )

        submitted = st.form_submit_button("🔮 Estimate Deployment Cost", use_container_width=True)


# ── Result Panel ───────────────────────────────────────────────────────────────
with right_col:
    if submitted:
        payload = {
            "site_id": site_id,
            "region": region,
            "premises_count": int(premises_count),
            "road_type": road_type,
            "trenching_type": trenching_type,
            "duct_available": duct_available,
            "terrain": terrain,
            "latitude": lat,
            "longitude": lon,
            "node_latitude": node_lat,
            "node_longitude": node_lon,
            "distance_to_node_m": float(distance_to_node),
        }
        if fibre_length > 0:
            payload["fibre_length_km"] = fibre_length

        with st.spinner("🤖 Agentic AI pipeline running..."):
            try:
                resp = requests.post(f"{API_URL}/estimate-cost", json=payload, timeout=60)
                data = resp.json()
            except Exception as e:
                st.error(f"API Error: {e}")
                st.stop()

        if not data.get("success"):
            st.error(f"❌ Estimation failed: {data.get('error')}")
            st.stop()

        result = data["result"]
        processed = data["processed_input"]
        total_cost = result["predicted_total_cost"]
        ci = result["confidence_interval"]
        breakdown = result["cost_breakdown"]
        qa_status = result["qa_status"]
        conf_score = result["confidence_score"]
        flags = result.get("qa_flags", [])
        explanation = result.get("explanation", "")

        # ── Key Metrics ───────────────────────────────────────────────────────
        st.markdown("### 💰 Cost Estimation Results")
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Cost", f"£{total_cost:,.0f}")
        m2.metric("Cost / Premise", f"£{result['cost_per_premise']:,.0f}")
        m3.metric("Cost / km", f"£{result['cost_per_km']:,.0f}")

        qa_badge = f'<span class="qa-pass">✅ {qa_status}</span>' if qa_status == "PASS" \
                   else f'<span class="qa-fail">⚠️ {qa_status}</span>'

        st.markdown(f"""
        <div class="metric-card">
            <span class="cost-highlight">£{total_cost:,.0f}</span>
            <span style="color:#666;font-size:0.9em"> total deployment cost</span><br>
            <small>90% CI: £{ci['low']:,.0f} – £{ci['high']:,.0f} &nbsp;|&nbsp;
            QA: {qa_badge} &nbsp;|&nbsp; Confidence: {conf_score}/100</small>
        </div>
        """, unsafe_allow_html=True)

        if flags:
            st.warning(f"⚠️ QA Flags: {', '.join(flags)}")
        if data.get("warnings"):
            for w in data["warnings"]:
                st.info(f"ℹ️ {w}")

        # ── Cost Breakdown ────────────────────────────────────────────────────
        st.markdown("#### 📊 Cost Breakdown")
        bd_df = pd.DataFrame([
            {"Component": k.replace("_", " ").title(), "Cost (£)": v,
             "Share (%)": round(100 * v / total_cost, 1)}
            for k, v in breakdown.items()
        ]).sort_values("Cost (£)", ascending=False)
        st.dataframe(bd_df, use_container_width=True, hide_index=True)
        st.bar_chart(bd_df.set_index("Component")["Cost (£)"])

    else:
        st.markdown("### 📌 How to Use")
        st.markdown("""
        1. Enter site details in the form ←
        2. Adjust terrain, road type, trenching method
        3. Click **Estimate Deployment Cost**
        4. View AI-powered cost estimate, breakdown, and map

        ---
        **Sample Scenario:**
        - Site ID: S104, 200 premises
        - Terrain: Rock, A-Road, Open-Cut
        - Delhi coordinates (lat 28.7041, lon 77.1025)
        - Distance to node: 1,500m
        """)


# ── Map + Explanation (below main columns) ─────────────────────────────────────
if submitted and "result" in locals() and data.get("success"):
    st.divider()
    map_col, exp_col = st.columns([1.2, 1], gap="large")

    with map_col:
        st.markdown("### 🗺️ GIS Network Map")
        try:
            from utils.gis_utils import generate_fttp_map
            map_html = generate_fttp_map(
                site_lat=lat,
                site_lon=lon,
                node_lat=node_lat,
                node_lon=node_lon,
                site_id=site_id,
                premises_count=int(premises_count),
                estimated_cost=total_cost,
                fibre_length_km=processed.get("fibre_length_km"),
                qa_status=qa_status,
            )
            if map_html:
                st.components.v1.html(map_html, height=420, scrolling=False)
            else:
                st.warning("Install folium for map: `pip install folium`")
        except Exception as e:
            st.error(f"Map error: {e}")

        # Site summary table
        st.markdown("**Site Parameters Used:**")
        site_df = pd.DataFrame([
            {"Parameter": k.replace("_", " ").title(), "Value": str(v)}
            for k, v in processed.items()
            if k not in ["node_latitude", "node_longitude"]
        ])
        st.dataframe(site_df, use_container_width=True, hide_index=True)

    with exp_col:
        st.markdown("### 🧠 AI Cost Explanation")
        if explanation:
            # Render each paragraph
            for para in explanation.split("\n\n"):
                if para.strip():
                    st.markdown(f'<div class="explanation-box">{para}</div>',
                                unsafe_allow_html=True)
                    st.markdown("")

        # Key drivers
        drivers = result.get("key_cost_drivers", [])
        if drivers:
            st.markdown("#### 🔑 Key Cost Drivers")
            for d in drivers[:6]:
                if d.get("cost"):
                    st.progress(
                        min(d["percentage"] / 100, 1.0),
                        text=f"{d['component'].replace('_', ' ').title()}: "
                             f"£{d['cost']:,.0f} ({d['percentage']}%)"
                    )

        # Agent pipeline log
        with st.expander("🔍 Agent Pipeline Log"):
            for step in data.get("pipeline_log", []):
                status_icon = "✅" if step["status"] == "success" else "❌"
                st.markdown(f"**{status_icon} {step['agent_name']}** — "
                            f"{step['execution_time_ms']:.1f}ms | Status: `{step['status']}`")
                if step.get("warnings"):
                    for w in step["warnings"]:
                        st.caption(f"⚠️ {w}")
                if step.get("errors"):
                    for e in step["errors"]:
                        st.caption(f"❌ {e}")

    # ── Export ────────────────────────────────────────────────────────────────
    st.divider()
    st.markdown("### 📥 Export")
    export_data = {
        "site_id": site_id,
        "estimated_total_cost": total_cost,
        "confidence_interval": ci,
        "cost_breakdown": breakdown,
        "qa_status": qa_status,
        "qa_confidence_score": conf_score,
        "processed_input": processed,
        "explanation_summary": explanation[:500] if explanation else "",
    }
    st.download_button(
        label="⬇️ Download Estimate (JSON)",
        data=json.dumps(export_data, indent=2),
        file_name=f"fttp_estimate_{site_id}.json",
        mime="application/json",
    )

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center><small>FTTP Agentic AI Cost Estimator · "
    "RandomForest ML · FastAPI · Streamlit · Folium GIS</small></center>",
    unsafe_allow_html=True
)