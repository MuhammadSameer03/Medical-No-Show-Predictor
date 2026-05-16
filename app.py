"""
app.py - Main Streamlit Application
=====================================
This is the entry point for the Medical Appointment No-Show Predictor.

Run with:
    streamlit run app.py

HOW STREAMLIT WORKS:
---------------------
Streamlit re-runs this entire script from top to bottom every time
a user interacts with a widget (button, slider, etc.).
That's why we use st.session_state to remember things between reruns.

PAGES IN THIS APP:
-------------------
1. 🔮 Predict       — Enter patient details and get a prediction
2. 📊 Analytics     — Charts and statistics from all predictions
3. 📋 Records       — Table of all past predictions from the database
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
import os

# ─── Add project root to Python path so we can import our modules ───
sys.path.insert(0, os.path.dirname(__file__))

from utils.database import create_tables, insert_prediction, load_all_records, get_summary_stats
from utils.predictor import predict_no_show

# ─────────────────────────────────────────────────────────
# PAGE CONFIGURATION (must be the FIRST streamlit command)
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Medical No-Show Predictor",
    page_icon="🏥",
    layout="wide",           # Use full browser width
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────
# CUSTOM CSS — Makes the app look clean and modern
# ─────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Import a clean medical-feeling font */
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    /* ── Sidebar styling ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
    }
    [data-testid="stSidebar"] * {
        color: #e0f0ff !important;
    }

    /* ── Metric cards ── */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #f8fbff 0%, #e8f4fd 100%);
        border: 1px solid #c8e4f8;
        border-radius: 12px;
        padding: 18px 22px;
        box-shadow: 0 2px 8px rgba(0,100,200,0.08);
    }
    [data-testid="stMetricLabel"] { color: #4a6fa5 !important; font-weight: 600; font-size: 13px; }
    [data-testid="stMetricValue"] { color: #1a3a5c !important; font-weight: 700; }

    /* ── Risk alert boxes ── */
    .risk-high {
        background: linear-gradient(135deg, #fff0f0, #ffe5e5);
        border-left: 5px solid #e53935;
        border-radius: 10px;
        padding: 20px 24px;
        margin: 12px 0;
    }
    .risk-medium {
        background: linear-gradient(135deg, #fffde7, #fff8e1);
        border-left: 5px solid #f9a825;
        border-radius: 10px;
        padding: 20px 24px;
        margin: 12px 0;
    }
    .risk-low {
        background: linear-gradient(135deg, #f0fff4, #e5f9ec);
        border-left: 5px solid #2e7d32;
        border-radius: 10px;
        padding: 20px 24px;
        margin: 12px 0;
    }

    /* ── Header banner ── */
    .header-banner {
        background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
        border-radius: 16px;
        padding: 32px 40px;
        color: white;
        margin-bottom: 28px;
        box-shadow: 0 8px 32px rgba(15,32,39,0.3);
    }
    .header-banner h1 { margin: 0 0 8px 0; font-size: 2.2rem; font-weight: 700; }
    .header-banner p  { margin: 0; opacity: 0.8; font-size: 1.05rem; }

    /* ── Section titles ── */
    .section-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: #1a3a5c;
        border-bottom: 3px solid #3b82f6;
        padding-bottom: 8px;
        margin: 24px 0 16px 0;
    }

    /* ── Tip box ── */
    .tip-box {
        background: #f0f7ff;
        border: 1px solid #bee3f8;
        border-radius: 10px;
        padding: 14px 18px;
        font-size: 0.9rem;
        color: #2b6cb0;
        margin: 10px 0;
    }

    /* ── Prediction outcome badge ── */
    .outcome-show    { color: #1b5e20; font-weight: 700; font-size: 1.8rem; }
    .outcome-noshow  { color: #b71c1c; font-weight: 700; font-size: 1.8rem; }

    /* ── Submit button ── */
    [data-testid="stButton"] > button {
        background: linear-gradient(135deg, #1a56db, #1e40af);
        color: white !important;
        border: none;
        border-radius: 10px;
        padding: 14px 32px;
        font-size: 1.05rem;
        font-weight: 600;
        width: 100%;
        cursor: pointer;
        transition: all 0.2s ease;
        box-shadow: 0 4px 15px rgba(26,86,219,0.35);
    }
    [data-testid="stButton"] > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(26,86,219,0.45);
    }

    /* ── Dataframe ── */
    [data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }

    /* ── Info box ── */
    .info-card {
        background: white;
        border-radius: 14px;
        padding: 22px;
        box-shadow: 0 2px 16px rgba(0,0,0,0.07);
        border: 1px solid #e5edf8;
        margin-bottom: 16px;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# INITIALISE DATABASE on first run
# ─────────────────────────────────────────────────────────
create_tables()


# ─────────────────────────────────────────────────────────
# SIDEBAR — Navigation and info
# ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏥 NoShow Predictor")
    st.markdown("---")

    # Navigation buttons — use session_state to track current page
    page = st.radio(
        "Navigate",
        ["🔮 Predict", "📊 Analytics", "📋 Records"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("""
    **How it works:**
    1. Enter patient details
    2. Click **Predict**
    3. Get no-show risk score
    4. View analytics dashboard
    """)

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.8rem; opacity:0.7;'>
    🤖 Powered by <b>Random Forest</b><br>
    🎓 Built for ML learners<br>
    📚 Uses SQLite + Scikit-learn
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# PAGE 1: PREDICTION
# ═══════════════════════════════════════════════════════════════
if page == "🔮 Predict":

    # Header banner
    st.markdown("""
    <div class="header-banner">
        <h1>🔮 No-Show Predictor</h1>
        <p>Enter patient details below to predict appointment attendance risk</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Two column layout: form on left, result on right ──
    col_form, col_result = st.columns([1, 1], gap="large")

    with col_form:
        st.markdown('<div class="section-title">📋 Patient Details</div>', unsafe_allow_html=True)

        # ── Input widgets ──
        # Each widget stores its value automatically in Streamlit's widget state

        age = st.slider(
            "👤 Patient Age",
            min_value=1,
            max_value=90,
            value=35,
            help="Drag to set the patient's age"
        )

        gender = st.selectbox(
            "⚤ Gender",
            options=["Female", "Male"],
            help="Select the patient's gender"
        )

        waiting_days = st.slider(
            "📅 Waiting Days",
            min_value=0,
            max_value=90,
            value=10,
            help="Days between scheduling and the appointment date"
        )

        sms_received = st.selectbox(
            "📱 SMS Reminder Sent?",
            options=["Yes", "No"],
            help="Was an SMS appointment reminder sent to the patient?"
        )
        # Convert Yes/No to 1/0 for the model
        sms_val = 1 if sms_received == "Yes" else 0

        previous_no_shows = st.slider(
            "❌ Previous No-Shows",
            min_value=0,
            max_value=10,
            value=0,
            help="How many times has this patient previously missed an appointment?"
        )

        # ── Tip about the inputs ──
        st.markdown("""
        <div class="tip-box">
        💡 <b>Tip:</b> Higher waiting days and more previous no-shows
        increase the predicted risk. SMS reminders help reduce it!
        </div>
        """, unsafe_allow_html=True)

        # ── Predict Button ──
        predict_clicked = st.button("🔮 Predict Attendance", use_container_width=True)

    with col_result:
        st.markdown('<div class="section-title">📊 Prediction Result</div>', unsafe_allow_html=True)

        if predict_clicked:
            # ── Run prediction ──
            try:
                result = predict_no_show(
                    age=age,
                    gender=gender,
                    waiting_days=waiting_days,
                    sms_received=sms_val,
                    previous_no_shows=previous_no_shows
                )

                # ── Save to database ──
                insert_prediction(
                    age=age,
                    gender=gender,
                    waiting_days=waiting_days,
                    sms_received=sms_val,
                    previous_no_shows=previous_no_shows,
                    prediction=result['prediction'],
                    probability=result['probability']
                )

                # ── Display risk level with color ──
                risk_class = f"risk-{result['risk_level'].lower()}"
                risk_emoji = {"Low": "✅", "Medium": "⚠️", "High": "🚨"}[result['risk_level']]
                outcome_class = "outcome-show" if result['prediction'] == 'Show' else "outcome-noshow"
                outcome_emoji = "✅" if result['prediction'] == 'Show' else "❌"

                st.markdown(f"""
                <div class="{risk_class}">
                    <div style="font-size:0.85rem; font-weight:600; opacity:0.7; margin-bottom:6px;">
                        PREDICTED OUTCOME
                    </div>
                    <div class="{outcome_class}">
                        {outcome_emoji} {result['prediction']}
                    </div>
                    <div style="margin-top:12px; font-size:0.95rem;">
                        <b>No-Show Risk:</b> {result['risk_pct']}<br>
                        <b>Risk Level:</b> {risk_emoji} {result['risk_level']}<br>
                        <b>Show Probability:</b> {result['show_prob']*100:.1f}%
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # ── Gauge chart for risk ──
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=result['probability'] * 100,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "No-Show Risk %", 'font': {'size': 18, 'color': '#1a3a5c'}},
                    number={'suffix': '%', 'font': {'size': 36, 'color': '#1a3a5c'}},
                    gauge={
                        'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#888"},
                        'bar': {'color': "#1a56db"},
                        'bgcolor': "white",
                        'borderwidth': 2,
                        'bordercolor': "#e5edf8",
                        'steps': [
                            {'range': [0, 35],  'color': '#e5f9ec'},   # Low risk — green
                            {'range': [35, 60], 'color': '#fff8e1'},   # Medium — yellow
                            {'range': [60, 100],'color': '#ffe5e5'},   # High — red
                        ],
                        'threshold': {
                            'line': {'color': "#e53935", 'width': 4},
                            'thickness': 0.85,
                            'value': result['probability'] * 100
                        }
                    }
                ))
                fig_gauge.update_layout(
                    height=280,
                    margin=dict(t=60, b=20, l=30, r=30),
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig_gauge, use_container_width=True)

                # ── Factor breakdown ──
                st.markdown('<div class="section-title">🔍 Risk Factor Breakdown</div>', unsafe_allow_html=True)

                factors = {
                    "Age": age,
                    "Gender": gender,
                    "Waiting Days": f"{waiting_days} days",
                    "SMS Reminder": "✅ Yes" if sms_val == 1 else "❌ No",
                    "Prev. No-Shows": previous_no_shows
                }
                for k, v in factors.items():
                    st.markdown(f"- **{k}:** {v}")

            except FileNotFoundError as e:
                # Friendly error if model hasn't been trained yet
                st.error(str(e))
                st.info("Run `python train_model.py` in your terminal first, then refresh this page.")

        else:
            # Default state before prediction is made
            st.markdown("""
            <div class="info-card" style="text-align:center; padding: 60px 30px;">
                <div style="font-size: 4rem;">🏥</div>
                <div style="font-size: 1.1rem; color: #4a6fa5; margin-top: 16px; font-weight: 500;">
                    Fill in the patient details<br>and click <b>Predict Attendance</b>
                </div>
                <div style="font-size: 0.85rem; color: #9ab; margin-top: 12px;">
                    Results will appear here
                </div>
            </div>
            """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# PAGE 2: ANALYTICS DASHBOARD
# ═══════════════════════════════════════════════════════════════
elif page == "📊 Analytics":

    st.markdown("""
    <div class="header-banner">
        <h1>📊 Analytics Dashboard</h1>
        <p>Visualisation of all predictions stored in the database</p>
    </div>
    """, unsafe_allow_html=True)

    # Load all records
    df = load_all_records()
    stats = get_summary_stats()

    if df.empty:
        st.info("📭 No data yet! Go to **🔮 Predict** and make some predictions first.")
        st.stop()

    # ── Summary Metric Cards ──
    st.markdown('<div class="section-title">📈 Summary Statistics</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Predictions", stats['total'])
    c2.metric("Predicted Show",    stats['shows'])
    c3.metric("Predicted No-Show", stats['no_shows'])
    c4.metric("Avg No-Show Risk",  f"{stats['avg_risk']}%")

    st.markdown("---")

    # ── Row 1: Pie chart + Bar chart ──
    row1_left, row1_right = st.columns(2)

    with row1_left:
        st.markdown('<div class="section-title">🥧 Prediction Distribution</div>', unsafe_allow_html=True)
        pred_counts = df['prediction'].value_counts().reset_index()
        pred_counts.columns = ['Outcome', 'Count']

        fig_pie = px.pie(
            pred_counts,
            names='Outcome',
            values='Count',
            color='Outcome',
            color_discrete_map={'Show': '#2e7d32', 'No-Show': '#c62828'},
            hole=0.45
        )
        fig_pie.update_layout(
            height=320,
            margin=dict(t=20, b=20, l=20, r=20),
            paper_bgcolor='rgba(0,0,0,0)',
            legend=dict(orientation='h', yanchor='bottom', y=-0.15)
        )
        fig_pie.update_traces(textinfo='label+percent', textfont_size=13)
        st.plotly_chart(fig_pie, use_container_width=True)

    with row1_right:
        st.markdown('<div class="section-title">📊 Predictions by Gender</div>', unsafe_allow_html=True)
        gender_pred = df.groupby(['gender', 'prediction']).size().reset_index(name='Count')

        fig_bar = px.bar(
            gender_pred,
            x='gender',
            y='Count',
            color='prediction',
            barmode='group',
            color_discrete_map={'Show': '#1b5e20', 'No-Show': '#b71c1c'},
            labels={'gender': 'Gender', 'Count': 'Number of Predictions'}
        )
        fig_bar.update_layout(
            height=320,
            margin=dict(t=20, b=20, l=20, r=20),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            legend_title_text='Outcome'
        )
        fig_bar.update_xaxes(showgrid=False)
        fig_bar.update_yaxes(showgrid=True, gridcolor='#eee')
        st.plotly_chart(fig_bar, use_container_width=True)

    # ── Row 2: Risk distribution + Waiting days scatter ──
    row2_left, row2_right = st.columns(2)

    with row2_left:
        st.markdown('<div class="section-title">📉 Risk Probability Distribution</div>', unsafe_allow_html=True)
        fig_hist = px.histogram(
            df,
            x='probability',
            nbins=20,
            color='prediction',
            color_discrete_map={'Show': '#1565c0', 'No-Show': '#c62828'},
            labels={'probability': 'No-Show Probability', 'count': 'Frequency'},
            opacity=0.8
        )
        fig_hist.update_layout(
            height=300,
            margin=dict(t=20, b=20, l=20, r=20),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            bargap=0.05
        )
        fig_hist.update_xaxes(showgrid=False, tickformat='.0%')
        fig_hist.update_yaxes(showgrid=True, gridcolor='#eee')
        st.plotly_chart(fig_hist, use_container_width=True)

    with row2_right:
        st.markdown('<div class="section-title">⏳ Waiting Days vs Risk</div>', unsafe_allow_html=True)
        fig_scatter = px.scatter(
            df,
            x='waiting_days',
            y='probability',
            color='prediction',
            color_discrete_map={'Show': '#1565c0', 'No-Show': '#c62828'},
            opacity=0.65,
            labels={
                'waiting_days': 'Waiting Days',
                'probability': 'No-Show Risk'
            }
        )
        fig_scatter.update_layout(
            height=300,
            margin=dict(t=20, b=20, l=20, r=20),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        fig_scatter.update_yaxes(tickformat='.0%', showgrid=True, gridcolor='#eee')
        fig_scatter.update_xaxes(showgrid=False)
        st.plotly_chart(fig_scatter, use_container_width=True)

    # ── Row 3: Age distribution ──
    st.markdown('<div class="section-title">👥 Age Distribution by Outcome</div>', unsafe_allow_html=True)

    fig_age = px.box(
        df,
        x='prediction',
        y='age',
        color='prediction',
        color_discrete_map={'Show': '#1b5e20', 'No-Show': '#b71c1c'},
        points='all',
        labels={'prediction': 'Outcome', 'age': 'Patient Age'}
    )
    fig_age.update_layout(
        height=350,
        margin=dict(t=20, b=20, l=20, r=20),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        showlegend=False
    )
    fig_age.update_yaxes(showgrid=True, gridcolor='#eee')
    st.plotly_chart(fig_age, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
# PAGE 3: RECORDS TABLE
# ═══════════════════════════════════════════════════════════════
elif page == "📋 Records":

    st.markdown("""
    <div class="header-banner">
        <h1>📋 Appointment Records</h1>
        <p>All predictions saved to the SQLite database</p>
    </div>
    """, unsafe_allow_html=True)

    df = load_all_records()

    if df.empty:
        st.info("📭 No records yet! Make some predictions on the **🔮 Predict** page.")
        st.stop()

    # ── Filters ──
    st.markdown('<div class="section-title">🔍 Filter Records</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)

    with f1:
        filter_pred = st.selectbox("Prediction", ["All", "Show", "No-Show"])
    with f2:
        filter_gender = st.selectbox("Gender", ["All", "Male", "Female"])
    with f3:
        filter_risk = st.selectbox("Risk Level", ["All", "Low (<35%)", "Medium (35–60%)", "High (>60%)"])

    # Apply filters
    filtered = df.copy()

    if filter_pred != "All":
        filtered = filtered[filtered['prediction'] == filter_pred]

    if filter_gender != "All":
        filtered = filtered[filtered['gender'] == filter_gender]

    if filter_risk == "Low (<35%)":
        filtered = filtered[filtered['probability'] < 0.35]
    elif filter_risk == "Medium (35–60%)":
        filtered = filtered[(filtered['probability'] >= 0.35) & (filtered['probability'] < 0.60)]
    elif filter_risk == "High (>60%)":
        filtered = filtered[filtered['probability'] >= 0.60]

    st.markdown(f"**Showing {len(filtered)} of {len(df)} records**")

    # ── Rename and format columns for display ──
    display_df = filtered[[
        'id', 'age', 'gender', 'waiting_days', 'sms_received',
        'previous_no_shows', 'prediction', 'probability', 'created_at'
    ]].copy()

    display_df.columns = [
        'ID', 'Age', 'Gender', 'Waiting Days', 'SMS Sent',
        'Prev. No-Shows', 'Prediction', 'Risk (%)', 'Recorded At'
    ]

    # Format risk as percentage
    display_df['Risk (%)'] = (display_df['Risk (%)'] * 100).round(1).astype(str) + '%'
    display_df['SMS Sent'] = display_df['SMS Sent'].map({1: 'Yes', 0: 'No'})

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        height=500
    )

    # ── Download button ──
    csv_data = filtered.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="⬇️ Download as CSV",
        data=csv_data,
        file_name="appointment_records.csv",
        mime="text/csv"
    )
