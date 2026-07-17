import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from MainCode import UEBASystem
import time
from datetime import datetime
import json
from pathlib import Path

st.set_page_config(page_title="UEBA Security", layout="wide")

st.markdown("""
<style>
    .stApp {
        background-color: #FFFFFF;
    }
    .main-header {
        text-align: center;
        padding: 20px;
        background: linear-gradient(135deg, #FF8C00, #FF6B00);
        color: white;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    .main-header h1, .main-header p {
        color: white;
    }
    .metric-card {
        background: #F8F9FA;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #FF8C00;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .metric-card h4, .metric-card h2 {
        color: #000000;
    }
    .alert-box {
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        border-left: 6px solid;
    }
    .critical { background: #FFEBEE; border-color: #C62828; }
    .high { background: #FFF3E0; border-color: #E65100; }
    .medium { background: #FFF8E1; border-color: #F57F17; }
    .low { background: #E8F5E9; border-color: #2E7D32; }
    .stButton button {
        background: linear-gradient(135deg, #FF8C00, #FF6B00);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 500;
    }
    .stButton button:hover {
        background: linear-gradient(135deg, #FF6B00, #E65100);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: #F8F9FA;
        padding: 5px;
        border-radius: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        color: #000000;
        background: transparent;
        border-radius: 6px;
        padding: 8px 20px;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #FF8C00, #FF6B00) !important;
        color: white !important;
    }
    .stMarkdown, .stText, .stDataFrame, .stMetric {
        color: #000000;
    }
    h1, h2, h3, h4, h5, h6, p, label, div {
        color: #000000 !important;
    }
    .stSidebar {
        background: #F8F9FA;
        border-right: 1px solid #E0E0E0;
    }
    .stSidebar h1, .stSidebar h2, .stSidebar h3, .stSidebar p {
        color: #000000 !important;
    }
    .stExpander {
        background: #F8F9FA;
        border-radius: 8px;
        border: 1px solid #E0E0E0;
    }
    .stExpander > div {
        background: #F8F9FA;
        color: #000000;
    }
    .stDataFrame {
        background: #FFFFFF;
        border: 1px solid #E0E0E0;
        border-radius: 8px;
    }
    .stMetric {
        background: #F8F9FA;
        border-radius: 8px;
        padding: 10px;
    }
    .stMetric label, .stMetric div {
        color: #000000 !important;
    }
    .stSuccess { background: #E8F5E9; }
    .stInfo { background: #E3F2FD; }
    .stWarning { background: #FFF3E0; }
    .stError { background: #FFEBEE; }
    .stSelectbox > div > div {
        border: 1px solid #E0E0E0 !important;
        border-radius: 8px !important;
        background: #FFFFFF;
    }
    .stNumberInput > div > div > input {
        border: 1px solid #E0E0E0 !important;
        border-radius: 8px !important;
        background: #FFFFFF;
        color: #000000;
    }
    .stSlider > div > div > div {
        background: #FFD4A8 !important;
    }
    .stSlider > div > div > div > div {
        background: #FF8C00 !important;
    }
    .stCheckbox label {
        color: #000000 !important;
    }
    hr {
        border-color: #E0E0E0 !important;
    }
    .stCodeBlock {
        background: #F8F9FA !important;
        border: 1px solid #E0E0E0 !important;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
    <h1>UEBA Security System</h1>
    <p>User and Entity Behavior Analytics</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def get_system():
    return UEBASystem()


system = get_system()

if 'training_data' not in st.session_state:
    st.session_state.training_data = None
if 'monitoring' not in st.session_state:
    st.session_state.monitoring = False
if 'live_data' not in st.session_state:
    st.session_state.live_data = []

with st.sidebar:
    st.markdown("## Control Panel")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Start"):
            st.session_state.monitoring = True
    with col2:
        if st.button("Stop"):
            st.session_state.monitoring = False

    st.divider()

    st.markdown("## Data Collection")
    hours = st.selectbox("Duration (hours)", [1, 6, 12, 24, 48], index=3)
    if st.button("Collect Data"):
        with st.spinner(f"Collecting for {hours} hours..."):
            X, path = system.collect_data(hours)
            st.session_state.training_data = X
            st.success(f"Collected {len(X)} samples")

    st.divider()

    st.markdown("## Model")
    if st.button("Train Model"):
        if st.session_state.training_data is not None:
            with st.spinner("Training..."):
                path = system.train_model(st.session_state.training_data)
                st.success("Model trained!")
        else:
            st.error("Collect data first!")

    if st.button("Load Model"):
        models = list(system.model_dir.glob("*.pkl"))
        if models:
            system.model.load(max(models, key=lambda x: x.stat().st_mtime))
            st.success("Model loaded!")
        else:
            st.warning("No models found")

    st.divider()

    if st.button("Full Pipeline"):
        with st.spinner(f"Running for {hours} hours..."):
            X, data_path, model_path = system.full_pipeline(hours)
            st.session_state.training_data = X
            st.success("Pipeline complete!")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <h4>Status</h4>
        <h2 style="color: {'#4CAF50' if st.session_state.monitoring else '#9E9E9E'}">
            {'Active' if st.session_state.monitoring else 'Idle'}
        </h2>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <h4>Model</h4>
        <h2 style="color: {'#4CAF50' if system.model.is_trained else '#F44336'}">
            {'Trained' if system.model.is_trained else 'Not Trained'}
        </h2>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <h4>Anomalies</h4>
        <h2 style="color: #FF6B00;">{len(system.alerts)}</h2>
    </div>
    """, unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Monitor", "Training", "Reports"])

with tab1:
    if st.session_state.monitoring and system.model.is_trained:
        chart_placeholder = st.empty()
        alert_placeholder = st.empty()

        start = time.time()
        while time.time() - start < 60 and st.session_state.monitoring:
            features = system.collector.collect_features()
            sample = system.collector.collect_sample()

            if system.model.is_trained:
                is_anomaly, error = system.model.detect(sample)

                data_point = {
                    'timestamp': datetime.now(),
                    'score': error,
                    'is_anomaly': is_anomaly,
                    'connections': features.get('num_connections', 0),
                    'cpu': features.get('cpu_percent', 0)
                }
                st.session_state.live_data.append(data_point)

                if st.session_state.live_data:
                    df = pd.DataFrame(st.session_state.live_data)
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=df['timestamp'], y=df['score'],
                                             mode='lines+markers',
                                             marker=dict(color=['red' if x else 'orange' for x in df['is_anomaly']])))
                    fig.update_layout(height=400, title="Anomaly Score")
                    fig.update_layout(plot_bgcolor='#F8F9FA', paper_bgcolor='#F8F9FA')
                    chart_placeholder.plotly_chart(fig, use_container_width=True)

                    if is_anomaly:
                        analysis = system.classify_anomaly(features)
                        alert_placeholder.markdown(f"""
                        <div class="alert-box {analysis['severity']}">
                            <b>Anomaly Detected!</b><br>
                            Severity: {analysis['severity'].upper()}<br>
                            {', '.join([t['description'] for t in analysis['threats']])}
                        </div>
                        """, unsafe_allow_html=True)

                        with st.expander("Details"):
                            for t in analysis['threats']:
                                st.write(f"- {t['description']}")
                            st.write("Recommendations:")
                            for r in analysis['recommendations']:
                                st.write(f"- {r}")

            time.sleep(5)

        st.session_state.monitoring = False
        st.success("Monitoring complete")

    elif not system.model.is_trained:
        st.warning("Train model first")
    else:
        st.info("Click Start to monitor")

with tab2:
    st.markdown("## Training Data")
    if st.session_state.training_data is not None:
        st.write(f"Samples: {len(st.session_state.training_data)}")
        st.write(f"Features: {st.session_state.training_data.shape[1]}")
        if st.button("Preview"):
            st.dataframe(pd.DataFrame(st.session_state.training_data[:5]))
    else:
        st.info("No data loaded")

    st.markdown("## Model Info")
    if system.model.is_trained:
        st.write(f"Threshold: {system.model.threshold:.4f}")
    else:
        st.info("Model not trained")

with tab3:
    st.markdown("## Reports")
    if system.alerts:
        df = pd.DataFrame(system.alerts)
        df['severity'] = df['analysis'].apply(lambda x: x['severity'])
        st.dataframe(df[['timestamp', 'severity']])

        if st.button("Generate Report"):
            report = system.generate_report()
            st.success("Report saved")
            with open("reports/report.json", 'r') as f:
                st.download_button("Download", data=f.read(), file_name="report.json")
    else:
        st.info("No alerts")

st.divider()
st.markdown("UEBA Security System - Powered by PyTorch")