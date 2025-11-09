import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import numpy as np

st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
        .main {
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        }
        
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
            box-shadow: 4px 0 15px rgba(0,0,0,0.3);
        }
        
        [data-testid="stSidebar"] * {
            color: white !important;
        }
        
        [data-testid="stSidebar"] h2 {
            font-size: 1.6rem !important;
            font-weight: 800 !important;
            text-align: center;
            margin: 0 !important;
            padding: 0 !important;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
            white-space: nowrap;
        }
        
        [data-testid="stSidebar"] h3 {
            font-size: 1.1rem !important;
            font-weight: 700 !important;
        }
        
        [data-testid="stSidebar"] .stButton > button {
            width: 100%;
            border-radius: 10px;
            padding: 0.75rem 1rem;
            font-weight: 600;
            font-size: 0.95rem;
            text-align: left;
            transition: all 0.3s ease;
            background: rgba(255,255,255,0.08);
            border: 1px solid rgba(255,255,255,0.1);
            color: white !important;
            margin: 0.3rem 0;
        }
        
        [data-testid="stSidebar"] .stButton > button:hover {
            background: rgba(255,255,255,0.15);
            transform: translateX(5px);
            box-shadow: 0 4px 15px rgba(76, 175, 80, 0.3);
        }
        
        [data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            box-shadow: 0 4px 20px rgba(102, 126, 234, 0.4);
        }
        
        [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
            transform: translateX(5px) scale(1.02);
        }
        
        .sidebar-stats {
            background: rgba(255,255,255,0.1);
            padding: 1.5rem;
            border-radius: 12px;
            margin: 1.5rem 0;
            border: 1px solid rgba(255,255,255,0.2);
            backdrop-filter: blur(10px);
        }
        
        .sidebar-stats h3 {
            font-size: 1.2rem !important;
            margin-bottom: 1rem !important;
            color: #4CAF50 !important;
            text-align: center;
        }
        
        .stat-item {
            padding: 0.5rem 0;
            border-bottom: 1px solid rgba(255,255,255,0.1);
        }
        
        .stat-item:last-child {
            border-bottom: none;
        }
        
        .developer-card {
            background: linear-gradient(135deg, rgba(102, 126, 234, 0.2) 0%, rgba(118, 75, 162, 0.2) 100%);
            padding: 1.5rem;
            border-radius: 12px;
            text-align: center;
            margin-top: 1.5rem;
            border: 1px solid rgba(255,255,255,0.2);
        }
        
        .developer-card h3 {
            color: #4CAF50 !important;
            margin-bottom: 0.5rem !important;
        }
        
        .stMetric {
            background: rgba(255, 255, 255, 0.9);
            backdrop-filter: blur(10px);
            padding: 20px;
            border-radius: 16px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.1);
            border: 1px solid rgba(255, 255, 255, 0.18);
            text-align: center;
            transition: transform 0.3s ease;
        }
        
        .stMetric:hover {
            transform: translateY(-5px);
            box-shadow: 0 12px 40px rgba(0,0,0,0.15);
        }
        
        h1 {
            color: #1e3c72;
            font-weight: 700;
            font-size: 2.5rem !important;
            margin-bottom: 0.5rem !important;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
        }
        
        h2, h3 {
            color: #2a5298;
            font-weight: 600;
        }
        
        [data-testid="stMetricValue"] {
            font-size: 2rem !important;
            font-weight: 700 !important;
            color: #1e3c72 !important;
        }
        
        [data-testid="stMetricLabel"] {
            font-size: 0.95rem !important;
            color: #666 !important;
            font-weight: 500 !important;
        }
        
        .card {
            background: white;
            padding: 25px;
            border-radius: 16px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.08);
            margin-bottom: 20px;
            border: 1px solid rgba(0,0,0,0.05);
        }
        
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        
        .stButton>button {
            border-radius: 10px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 0.5rem 2rem;
            font-weight: 600;
            transition: all 0.3s ease;
        }
        
        .stButton>button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
        }
        
        .stRadio {
            display: none;
        }
    </style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    data = pd.read_csv('../data/cleaned.csv')
    if 'Order Date' in data.columns:
        data['Order Date'] = pd.to_datetime(data['Order Date'])
        data.set_index('Order Date', inplace=True)
    else:
        data.index = pd.to_datetime(data.index)

    future = pd.read_csv('../reports/future_forecast.csv')
    if 'Order Date' in future.columns:
        future['Order Date'] = pd.to_datetime(future['Order Date'])
        future.set_index('Order Date', inplace=True)
    else:
        future.index = pd.to_datetime(future.index)
    return data, future

@st.cache_resource
def load_model():
    try:
        return joblib.load('./models/arima_model.pkl')
    except Exception as e:
        return None

data, future_forecast = load_data()
model = load_model()

total_sales = data['Sales'].sum()
avg_sales = data['Sales'].mean()
growth_rate = ((data['Sales'].iloc[-1] - data['Sales'].iloc[-12]) / data['Sales'].iloc[-12] * 100) if len(data) >= 12 else 0

if 'page' not in st.session_state:
    st.session_state.page = "🏠 Overview"

with st.sidebar:
    st.markdown("""
        <div style='text-align: center; padding: 1rem 0; margin-bottom: 1.5rem;'>
            <h2 style='margin: 0; font-size: 1.8rem; font-weight: 800; color: #4CAF50;'>📊 Sales Analytics</h2>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("<h3 style='text-align: center; color: #4CAF50; margin-bottom: 1rem;'>🧭 Navigation</h3>", unsafe_allow_html=True)
    
    pages = [
        ("🏠 Overview", "home"),
        ("📊 Historical Analysis", "history"),
        ("🔮 Forecast", "forecast"),
        ("🧾 Model Report", "report"),
        ("📈 Analytics", "analytics")
    ]
    
    for page_name, page_id in pages:
        is_active = st.session_state.page == page_name
        
        col1, col2, col3 = st.columns([0.1, 1, 0.1])
        with col2:
            if st.button(
                page_name, 
                key=page_id, 
                use_container_width=True,
                type="primary" if is_active else "secondary"
            ):
                st.session_state.page = page_name
                st.rerun()
    
    st.markdown("---")
    st.markdown("""
        <div class="sidebar-stats">
            <h3>📌 Quick Stats</h3>
            <div class="stat-item">
                <strong>💰 Total Sales</strong><br>
                ${:,.0f}
            </div>
            <div class="stat-item">
                <strong>📊 Avg Monthly</strong><br>
                ${:,.0f}
            </div>
            <div class="stat-item">
                <strong>📈 YoY Growth</strong><br>
                {:+.1f}%
            </div>
            <div class="stat-item">
                <strong>📅 Data Points</strong><br>
                {} months
            </div>
        </div>
    """.format(total_sales, avg_sales, growth_rate, len(data)), unsafe_allow_html=True)
    
    
    st.markdown("---")
    st.markdown("""
        <div class="developer-card">
            <h3>👨‍💻 Developer</h3>
            <p style="font-size: 1.1rem; font-weight: 600; margin: 0.5rem 0;">Usama Mubashar</p>
            <p style="font-size: 0.9rem; opacity: 0.8;">Data Science Intern</p>
            <div style="margin-top: 1rem;">
                <a href="mailto:usamamubasharc2545@gmail.com" style="margin: 0 0.5rem; color: white; text-decoration: none; font-size: 1.2rem;" title="Email">📧</a>
                <a href="https://github.com/usama-Mubashar" target="_blank" style="margin: 0 0.5rem; color: white; text-decoration: none; font-size: 1.2rem;" title="GitHub">💼</a>
                <a href="https://www.linkedin.com/in/usama-mubashar/" target="_blank" style="margin: 0 0.5rem; color: white; text-decoration: none; font-size: 1.2rem;" title="LinkedIn">🔗</a>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("<p style='text-align: center; font-size: 0.8rem; opacity: 0.7;'>© 2024 Sales Analytics Dashboard</p>", unsafe_allow_html=True)

page = st.session_state.page

if page == "🏠 Overview":
    st.markdown("# 📊 Sales Forecasting Dashboard")
    st.markdown("### 🎯 AI-Powered Sales Predictions Using ARIMA Time Series Model")
    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "📅 Data Range",
            f"{data.index.min().strftime('%b %Y')}",
            f"to {data.index.max().strftime('%b %Y')}"
        )
    
    with col2:
        st.metric(
            "💰 Latest Sales",
            f"${data['Sales'].iloc[-1]:,.0f}",
            f"{((data['Sales'].iloc[-1] - data['Sales'].iloc[-2]) / data['Sales'].iloc[-2] * 100):+.1f}%"
        )
    
    with col3:
        st.metric(
            "📈 Next Month",
            f"${future_forecast['mean'].iloc[0]:,.0f}",
            "Forecast"
        )
    
    with col4:
        st.metric(
            "🎯 Avg Forecast",
            f"${future_forecast['mean'].mean():,.0f}",
            "Next 12 Months"
        )
    
    st.markdown("---")
    
    st.markdown("### 📊 Sales Trajectory: Historical & Forecast")
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=data.index,
        y=data['Sales'],
        mode='lines+markers',
        name='Historical Sales',
        line=dict(color='#2E86C1', width=3),
        marker=dict(size=6),
        hovertemplate='<b>Date:</b> %{x|%b %Y}<br><b>Sales:</b> $%{y:,.0f}<extra></extra>'
    ))
    
    fig.add_trace(go.Scatter(
        x=future_forecast.index,
        y=future_forecast['mean'],
        mode='lines+markers',
        name='Predicted Sales',
        line=dict(color='#E67E22', width=3, dash='dash'),
        marker=dict(size=6, symbol='diamond'),
        hovertemplate='<b>Date:</b> %{x|%b %Y}<br><b>Forecast:</b> $%{y:,.0f}<extra></extra>'
    ))
    
    fig.update_layout(
        title="Sales Performance & 12-Month Forecast",
        xaxis_title="Date",
        yaxis_title="Sales ($)",
        hovermode='x unified',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(size=12),
        height=500,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        xaxis=dict(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.1)'),
        yaxis=dict(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.1)')
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    st.markdown("### 💡 Key Insights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="card">
            <h4>📊 Historical Performance</h4>
            <ul>
                <li>Total historical sales: <strong>${:,.0f}</strong></li>
                <li>Average monthly sales: <strong>${:,.0f}</strong></li>
                <li>Best performing month: <strong>${:,.0f}</strong></li>
                <li>Year-over-Year growth: <strong>{:+.1f}%</strong></li>
            </ul>
        </div>
        """.format(
            total_sales,
            avg_sales,
            data['Sales'].max(),
            growth_rate
        ), unsafe_allow_html=True)
    
    with col2:
        forecast_growth = ((future_forecast['mean'].iloc[-1] - data['Sales'].iloc[-1]) / data['Sales'].iloc[-1] * 100)
        st.markdown("""
        <div class="card">
            <h4>🔮 Forecast Outlook</h4>
            <ul>
                <li>Predicted average: <strong>${:,.0f}</strong></li>
                <li>Expected peak: <strong>${:,.0f}</strong></li>
                <li>Expected low: <strong>${:,.0f}</strong></li>
                <li>12-month growth: <strong>{:+.1f}%</strong></li>
            </ul>
        </div>
        """.format(
            future_forecast['mean'].mean(),
            future_forecast['mean'].max(),
            future_forecast['mean'].min(),
            forecast_growth
        ), unsafe_allow_html=True)

elif page == "📊 Historical Analysis":
    st.markdown("# 📊 Historical Sales Analysis")
    st.markdown("### Deep dive into past performance trends")
    st.markdown("---")
    
    st.markdown("### 📈 Sales Trend with Moving Averages")
    
    data['MA_3'] = data['Sales'].rolling(window=3).mean()
    data['MA_6'] = data['Sales'].rolling(window=6).mean()
    
    fig1 = go.Figure()
    
    fig1.add_trace(go.Scatter(
        x=data.index,
        y=data['Sales'],
        mode='lines+markers',
        name='Actual Sales',
        line=dict(color='#117A65', width=2),
        marker=dict(size=5)
    ))
    
    fig1.add_trace(go.Scatter(
        x=data.index,
        y=data['MA_3'],
        mode='lines',
        name='3-Month MA',
        line=dict(color='#F39C12', width=2, dash='dash')
    ))
    
    fig1.add_trace(go.Scatter(
        x=data.index,
        y=data['MA_6'],
        mode='lines',
        name='6-Month MA',
        line=dict(color='#E74C3C', width=2, dash='dot')
    ))
    
    fig1.update_layout(
        xaxis_title="Date",
        yaxis_title="Sales ($)",
        hovermode='x unified',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=450
    )
    
    st.plotly_chart(fig1, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Monthly Distribution")
        
        fig_box = go.Figure()
        fig_box.add_trace(go.Box(
            y=data['Sales'],
            name='Sales Distribution',
            marker_color='#3498db',
            boxmean='sd'
        ))
        
        fig_box.update_layout(
            yaxis_title="Sales ($)",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            height=350
        )
        
        st.plotly_chart(fig_box, use_container_width=True)
    
    with col2:
        st.markdown("### 📅 Year-over-Year Comparison")
        
        data['Year'] = data.index.year
        data['Month'] = data.index.month
        
        recent_years = sorted(data['Year'].unique())[-3:]
        
        fig_yoy = go.Figure()
        
        for year in recent_years:
            year_data = data[data['Year'] == year]
            fig_yoy.add_trace(go.Scatter(
                x=year_data['Month'],
                y=year_data['Sales'],
                mode='lines+markers',
                name=str(year),
                line=dict(width=2),
                marker=dict(size=6)
            ))
        
        fig_yoy.update_layout(
            xaxis_title="Month",
            yaxis_title="Sales ($)",
            xaxis=dict(tickmode='linear', tick0=1, dtick=1),
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            height=350
        )
        
        st.plotly_chart(fig_yoy, use_container_width=True)
    
    st.markdown("---")
    st.markdown("### 🔍 Recent Sales Data")
    
    display_data = data[['Sales']].copy()
    display_data['Month'] = display_data.index.strftime('%B %Y')
    display_data = display_data[['Month', 'Sales']].tail(15)
    
    st.dataframe(
        display_data.style.format({'Sales': '${:,.2f}'}),
        use_container_width=True,
        height=400
    )

elif page == "🔮 Forecast":
    st.markdown("# 🔮 12-Month Sales Forecast")
    st.markdown("### AI-powered predictions for future sales performance")
    st.markdown("---")
    
    future_forecast = future_forecast.rename(columns={'mean': 'Predicted Sales'})
    future_forecast.index = pd.to_datetime(future_forecast.index)
    future_forecast['Month'] = future_forecast.index.strftime('%b %Y')
    
    avg_forecast = future_forecast['Predicted Sales'].mean()
    max_forecast = future_forecast['Predicted Sales'].max()
    min_forecast = future_forecast['Predicted Sales'].min()
    total_forecast = future_forecast['Predicted Sales'].sum()
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📆 Forecast Period", "12 Months")
    c2.metric("📊 Avg Prediction", f"${avg_forecast:,.0f}")
    c3.metric("📈 Peak Month", f"${max_forecast:,.0f}")
    c4.metric("💵 Total Expected", f"${total_forecast:,.0f}")
    
    st.markdown("---")
    
    st.markdown("### 📈 Monthly Forecast Breakdown")
    
    fig2 = go.Figure()
    
    fig2.add_trace(go.Bar(
        x=future_forecast['Month'],
        y=future_forecast['Predicted Sales'],
        marker=dict(
            color=future_forecast['Predicted Sales'],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Sales ($)")
        ),
        text=future_forecast['Predicted Sales'].apply(lambda x: f'${x:,.0f}'),
        textposition='outside',
        hovertemplate='<b>%{x}</b><br>Forecast: $%{y:,.0f}<extra></extra>'
    ))
    
    fig2.add_trace(go.Scatter(
        x=future_forecast['Month'],
        y=future_forecast['Predicted Sales'],
        mode='lines',
        name='Trend',
        line=dict(color='#E67E22', width=3),
        yaxis='y2'
    ))
    
    fig2.update_layout(
        yaxis_title="Predicted Sales ($)",
        xaxis_title="Month",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=500,
        showlegend=False,
        yaxis2=dict(overlaying='y', side='right', showgrid=False, showticklabels=False)
    )
    
    st.plotly_chart(fig2, use_container_width=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 📅 Detailed Forecast Table")
        
        display_forecast = future_forecast[['Month', 'Predicted Sales']].copy()
        display_forecast['Growth'] = display_forecast['Predicted Sales'].pct_change() * 100
        display_forecast['Growth'] = display_forecast['Growth'].fillna(0)
        
        st.dataframe(
            display_forecast.style.format({
                'Predicted Sales': '${:,.2f}',
                'Growth': '{:+.1f}%'
            }),
            use_container_width=True,
            height=500
        )
    
    with col2:
        st.markdown("### 🎯 Forecast Summary")
        
        st.markdown(f"""
        <div class="card">
            <p><strong>Highest Month:</strong><br>{future_forecast.loc[future_forecast['Predicted Sales'].idxmax(), 'Month']}</p>
            <p><strong>Lowest Month:</strong><br>{future_forecast.loc[future_forecast['Predicted Sales'].idxmin(), 'Month']}</p>
            <p><strong>Variance:</strong><br>${max_forecast - min_forecast:,.0f}</p>
            <p><strong>Std Deviation:</strong><br>${future_forecast['Predicted Sales'].std():,.0f}</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("### 💾 Export Data")
        csv = future_forecast.to_csv()
        st.download_button(
            label="📥 Download Forecast CSV",
            data=csv,
            file_name="sales_forecast.csv",
            mime="text/csv"
        )

elif page == "🧾 Model Report":
    st.markdown("# 🧾 Model Performance Report")
    st.markdown("### Technical details and validation metrics")
    st.markdown("---")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 📄 Model Evaluation Details")
        try:
            with open('../reports/model_performance_report.txt', 'r') as f:
                report = f.read()
            st.text_area("", report, height=500, label_visibility="collapsed")
        except FileNotFoundError:
            st.error("⚠️ model_performance_report.txt file not found in '../reports/'. Please ensure the file exists.")
    
    with col2:
        st.markdown("### ℹ️ Model Information")
        
        st.info("""
        **Model Type:** ARIMA  
        **Purpose:** Time Series Forecasting  
        **Training Data:** Historical Sales  
        **Forecast Horizon:** 12 Months
        """)
        
        st.markdown("### 🎯 Key Features")
        st.markdown("""
        - ✅ Seasonal patterns detection
        - ✅ Trend analysis
        - ✅ Confidence intervals
        - ✅ Automated parameter selection
        """)
        
        if model is not None:
            st.success("✅ Model loaded successfully")
        else:
            st.info("ℹ️ Model: Using default configuration")

elif page == "📈 Analytics":
    st.markdown("# 📈 Advanced Analytics")
    st.markdown("### Statistical insights and pattern analysis")
    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📊 Mean Sales", f"${data['Sales'].mean():,.0f}")
    with col2:
        st.metric("📈 Median Sales", f"${data['Sales'].median():,.0f}")
    with col3:
        st.metric("📉 Std Deviation", f"${data['Sales'].std():,.0f}")
    with col4:
        st.metric("🎯 Coefficient of Variation", f"{(data['Sales'].std() / data['Sales'].mean() * 100):.1f}%")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Sales Distribution")
        
        fig_hist = px.histogram(
            data,
            x='Sales',
            nbins=30,
            title="Sales Frequency Distribution",
            color_discrete_sequence=['#3498db']
        )
        
        fig_hist.update_layout(
            xaxis_title="Sales ($)",
            yaxis_title="Frequency",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            showlegend=False,
            height=400
        )
        
        st.plotly_chart(fig_hist, use_container_width=True)
    
    with col2:
        st.markdown("### 📈 Cumulative Sales")
        
        data_sorted = data['Sales'].sort_values(ascending=False).reset_index(drop=True)
        cumulative = (data_sorted.cumsum() / data_sorted.sum() * 100)
        
        fig_cum = go.Figure()
        fig_cum.add_trace(go.Scatter(
            x=list(range(len(cumulative))),
            y=cumulative,
            mode='lines',
            fill='tonexty',
            line=dict(color='#e74c3c', width=3)
        ))
        
        fig_cum.update_layout(
            title="Cumulative Distribution",
            xaxis_title="Rank",
            yaxis_title="Cumulative %",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            height=400
        )
        
        st.plotly_chart(fig_cum, use_container_width=True)
    
    st.markdown("---")
    st.markdown("### 📋 Statistical Summary")
    
    summary_stats = data['Sales'].describe()
    
    summary_df = pd.DataFrame({
        'Metric': ['Count', 'Mean', 'Std Dev', 'Min', '25%', 'Median', '75%', 'Max'],
        'Value': [
            f"{summary_stats['count']:.0f}",
            f"${summary_stats['mean']:,.2f}",
            f"${summary_stats['std']:,.2f}",
            f"${summary_stats['min']:,.2f}",
            f"${summary_stats['25%']:,.2f}",
            f"${summary_stats['50%']:,.2f}",
            f"${summary_stats['75%']:,.2f}",
            f"${summary_stats['max']:,.2f}"
        ]
    })
    
    st.dataframe(summary_df, use_container_width=True, hide_index=True)