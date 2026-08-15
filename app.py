"""
NovaMart Marketing Analytics Dashboard
=======================================
Masters of AI in Business — Data Visualization Assignment

A complete Streamlit implementation of all required visualizations:
Executive Overview, Campaign Analytics, Customer Insights, Product Performance,
Geographic Analysis, Attribution & Funnel, and ML Model Evaluation — plus the
bonus Sankey diagram and Precision-Recall curve.

Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent

def find_data_dir() -> Path:
    """Locate dataset CSV files in the root or under a data/ subfolder."""
    candidates = [DATA_DIR, DATA_DIR / "data"]
    for candidate in candidates:
        if (candidate / "campaign_performance.csv").exists():
            return candidate
    return DATA_DIR

# =============================================================================
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="NovaMart Marketing Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# FIXED COLOR MAPS — one color per entity, consistent across every chart
# (mirrors the palette used in the companion web dashboard)
# =============================================================================
CHANNEL_COLORS = {
    "Google Ads": "#2a78d6", "Email": "#eb6834", "Facebook": "#1baf7a",
    "Instagram": "#eda100", "LinkedIn": "#e87ba4", "Organic Search": "#008300",
    "Referral": "#4a3aa7", "Direct": "#e34948",
}
REGION_COLORS = {"North": "#2a78d6", "South": "#eb6834", "East": "#1baf7a", "West": "#eda100", "Central": "#e87ba4"}
SEGMENT_COLORS = {"Premium": "#2a78d6", "Regular": "#eb6834", "Budget": "#1baf7a", "New": "#eda100", "Churned": "#e87ba4"}
NPS_COLORS = {"Promoter": "#0ca30c", "Passive": "#fab219", "Detractor": "#d03b3b"}
ACQ_COLORS = {"Paid Search": "#2a78d6", "Organic": "#eb6834", "Social Media": "#1baf7a", "Referral": "#eda100", "Partner": "#e87ba4", "Offline Event": "#008300"}
CAMPAIGN_TYPE_COLORS = {"Brand Awareness": "#2a78d6", "Lead Generation": "#eb6834", "Product Launch": "#1baf7a", "Retargeting": "#eda100", "Seasonal Sale": "#e87ba4"}
CATEGORY_COLORS = {"Electronics": "#2a78d6", "Fashion": "#eb6834", "Home & Living": "#1baf7a"}
CAT_SEQUENCE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]

# =============================================================================
# DATA LOADING (cached)
# =============================================================================
@st.cache_data
def load_data():
    """Load and lightly clean all NovaMart datasets."""
    data = {}
    data_path = find_data_dir()
    try:
        # NOTE: dates in campaign_performance.csv are DAY/MONTH/YEAR (e.g. 08/09/2023
        # = 8 Sep 2023) — verified against the day_of_week column. Parsing without
        # dayfirst=True silently misreads these as month/day/year.
        data["campaigns"] = pd.read_csv(data_path / "campaign_performance.csv", dayfirst=True, parse_dates=["date"])
        data["customers"] = pd.read_csv(data_path / "customer_data.csv")
        data["products"] = pd.read_csv(data_path / "product_sales.csv")
        data["leads"] = pd.read_csv(data_path / "lead_scoring_results.csv")
        data["feature_importance"] = pd.read_csv(data_path / "feature_importance.csv")
        data["learning_curve"] = pd.read_csv(data_path / "learning_curve.csv")
        data["geographic"] = pd.read_csv(data_path / "geographic_data.csv")
        data["attribution"] = pd.read_csv(data_path / "channel_attribution.csv")
        data["funnel"] = pd.read_csv(data_path / "funnel_data.csv")
        data["journey"] = pd.read_csv(data_path / "customer_journey.csv")
        data["correlation"] = pd.read_csv(data_path / "correlation_matrix.csv", index_col=0)
        return data
    except FileNotFoundError as e:
        st.error(f"Data file not found: {e}")
        st.info(f"Expected all CSVs alongside app.py or in a data/ folder under: {DATA_DIR}")
        return None


def format_inr(v):
    """Compact Indian-style currency formatting (Cr / L / K)."""
    sign = "-" if v < 0 else ""
    v = abs(v)
    if v >= 1e7:
        return f"{sign}₹{v/1e7:.2f} Cr"
    if v >= 1e5:
        return f"{sign}₹{v/1e5:.2f} L"
    if v >= 1e3:
        return f"{sign}₹{v/1e3:.1f}K"
    return f"{sign}₹{v:.0f}"


# =============================================================================
# SIDEBAR NAVIGATION
# =============================================================================
def sidebar():
    st.sidebar.markdown("## 📊 NovaMart Analytics")
    st.sidebar.caption("Marketing Analytics · FY2023–2024 · India")
    st.sidebar.markdown("---")
    page = st.sidebar.radio(
        "Navigate to:",
        [
            "🏠 Executive Overview",
            "📈 Campaign Analytics",
            "👥 Customer Insights",
            "📦 Product Performance",
            "🗺️ Geographic Analysis",
            "🎯 Attribution & Funnel",
            "🤖 ML Model Evaluation",
        ],
    )
    st.sidebar.markdown("---")
    st.sidebar.info("Masters of AI in Business\nData Visualization Assignment")
    return page


# =============================================================================
# PAGE 1 — EXECUTIVE OVERVIEW
# =============================================================================
def page_executive_overview(data):
    st.title("🏠 Executive Overview")
    st.markdown("Key performance metrics at a glance")

    campaigns, customers = data["campaigns"], data["customers"]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Revenue", format_inr(campaigns["revenue"].sum()))
    with col2:
        st.metric("Total Conversions", f"{campaigns['conversions'].sum():,}")
    with col3:
        st.metric("Avg ROAS", f"{campaigns.loc[campaigns['roas'] > 0, 'roas'].mean():.2f}x")
    with col4:
        churn = customers["is_churned"].mean() * 100
        st.metric("Total Customers", f"{len(customers):,}", delta=f"{churn:.1f}% churned", delta_color="inverse")

    st.markdown("---")

    st.subheader("📈 Revenue Trend Over Time")
    gran = st.radio("Granularity", ["Daily", "Weekly", "Monthly"], index=2, horizontal=True, key="ov_gran")
    freq = {"Daily": "D", "Weekly": "W", "Monthly": "ME"}[gran]
    trend = campaigns.groupby(pd.Grouper(key="date", freq=freq))["revenue"].sum().reset_index()
    fig = px.line(trend, x="date", y="revenue", labels={"date": "", "revenue": "Revenue (₹)"})
    fig.update_traces(line_color="#2a78d6", fill="tozeroy", fillcolor="rgba(42,120,214,0.12)")
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📊 Revenue by Channel")
    metric = st.selectbox("Metric", ["revenue", "conversions", "roas"], format_func=str.title, key="ov_metric")
    if metric == "roas":
        agg = campaigns[campaigns["roas"] > 0].groupby("channel")["roas"].mean().sort_values().reset_index()
    else:
        agg = campaigns.groupby("channel")[metric].sum().sort_values().reset_index()
    fig = px.bar(agg, x=metric, y="channel", orientation="h", color="channel", color_discrete_map=CHANNEL_COLORS,
                 labels={metric: metric.title(), "channel": ""})
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# PAGE 2 — CAMPAIGN ANALYTICS
# =============================================================================
def page_campaign_analytics(data):
    st.title("📈 Campaign Analytics")
    campaigns = data["campaigns"]

    col1, col2, col3 = st.columns(3)
    with col1:
        sel_channels = st.multiselect("Channels", campaigns["channel"].unique(), default=list(campaigns["channel"].unique()))
    with col2:
        sel_regions = st.multiselect("Regions", campaigns["region"].unique(), default=list(campaigns["region"].unique()))
    with col3:
        date_range = st.date_input("Date Range", value=(campaigns["date"].min(), campaigns["date"].max()),
                                    min_value=campaigns["date"].min(), max_value=campaigns["date"].max())

    filtered = campaigns[
        campaigns["channel"].isin(sel_channels)
        & campaigns["region"].isin(sel_regions)
        & (campaigns["date"] >= pd.to_datetime(date_range[0]))
        & (campaigns["date"] <= pd.to_datetime(date_range[1]))
    ]
    st.download_button("⬇ Export filtered data (CSV)", filtered.to_csv(index=False), "novamart_campaigns_filtered.csv", "text/csv")
    st.markdown("---")

    # --- 2.1 Revenue trend (aggregation + channel breakdown) ---
    st.subheader("📈 Revenue Trend Over Time")
    gran = st.select_slider("Aggregation", options=["Daily", "Weekly", "Monthly"], value="Monthly", key="cp_gran")
    freq = {"Daily": "D", "Weekly": "W", "Monthly": "ME"}[gran]
    trend = filtered.groupby([pd.Grouper(key="date", freq=freq), "channel"])["revenue"].sum().reset_index()
    fig = px.line(trend, x="date", y="revenue", color="channel", color_discrete_map=CHANNEL_COLORS,
                  labels={"date": "", "revenue": "Revenue (₹)"})
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        # --- 1.2 Grouped bar: regional performance by quarter ---
        st.subheader("📊 Regional Performance by Quarter")
        year_choice = st.radio("Year", ["2023", "2024", "Both"], index=2, horizontal=True, key="cp_year")
        d = filtered if year_choice == "Both" else filtered[filtered["year"] == int(year_choice)]
        rq = d.groupby(["quarter", "region"])["revenue"].sum().reset_index()
        fig = px.bar(rq, x="quarter", y="revenue", color="region", barmode="group", color_discrete_map=REGION_COLORS,
                     category_orders={"quarter": ["Q1", "Q2", "Q3", "Q4"]}, labels={"revenue": "Revenue (₹)", "quarter": ""})
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        # --- 1.3 Stacked bar: campaign type contribution ---
        st.subheader("📊 Campaign Type Contribution")
        pct_mode = st.checkbox("Show as 100% stacked", key="cp_pct")
        ct = filtered.groupby([pd.Grouper(key="date", freq="ME"), "campaign_type"])["spend"].sum().reset_index()
        if pct_mode:
            ct["spend"] = ct["spend"] / ct.groupby("date")["spend"].transform("sum") * 100
        fig = px.bar(ct, x="date", y="spend", color="campaign_type", color_discrete_map=CAMPAIGN_TYPE_COLORS,
                     labels={"spend": "% of monthly spend" if pct_mode else "Spend (₹)", "date": ""})
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        # --- 2.2 Stacked area: cumulative conversions by channel ---
        st.subheader("📈 Cumulative Conversions by Channel")
        weekly = filtered.groupby([pd.Grouper(key="date", freq="W"), "channel"])["conversions"].sum().reset_index()
        weekly["cumulative"] = weekly.groupby("channel")["conversions"].cumsum()
        fig = px.area(weekly, x="date", y="cumulative", color="channel", color_discrete_map=CHANNEL_COLORS,
                      labels={"date": "", "cumulative": "Cumulative conversions"})
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        # --- 4.2 Bubble chart: channel performance matrix ---
        st.subheader("🔵 Channel Performance Matrix")
        agg = filtered.groupby("channel").agg(ctr=("ctr", "mean"), cvr=("conversion_rate", "mean"), spend=("spend", "sum")).reset_index()
        fig = px.scatter(agg, x="ctr", y="cvr", size="spend", color="channel", text="channel", color_discrete_map=CHANNEL_COLORS,
                         size_max=55, labels={"ctr": "Avg CTR (%)", "cvr": "Avg Conversion Rate (%)"})
        fig.update_traces(textposition="top center")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # --- 4.4 Calendar heatmap ---
    st.subheader("📅 Daily Performance Calendar")
    cc1, cc2 = st.columns([1, 3])
    with cc1:
        cal_year = st.selectbox("Year", sorted(campaigns["year"].unique()), key="cal_year")
        cal_metric = st.selectbox("Metric", ["revenue", "conversions", "spend"], format_func=str.title, key="cal_metric")
    d = campaigns[campaigns["year"] == cal_year].copy()
    d["week"] = d["date"].dt.isocalendar().week
    d["dow"] = d["date"].dt.dayofweek
    pivot = d.pivot_table(index="dow", columns="week", values=cal_metric, aggfunc="sum")
    fig = go.Figure(go.Heatmap(z=pivot.values, x=pivot.columns, y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                                colorscale="Blues", colorbar=dict(title=cal_metric.title())))
    fig.update_layout(height=260, xaxis_title="Week of year", yaxis_title="")
    with cc2:
        st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# PAGE 3 — CUSTOMER INSIGHTS
# =============================================================================
def page_customer_insights(data):
    st.title("👥 Customer Insights")
    customers = data["customers"]

    col1, col2 = st.columns(2)
    with col1:
        sel_segments = st.multiselect("Segments", customers["customer_segment"].unique(), default=list(customers["customer_segment"].unique()))
    with col2:
        sel_acq = st.multiselect("Acquisition Channel", customers["acquisition_channel"].unique(), default=list(customers["acquisition_channel"].unique()))
    filtered = customers[customers["customer_segment"].isin(sel_segments) & customers["acquisition_channel"].isin(sel_acq)]
    st.download_button("⬇ Export filtered data (CSV)", filtered.to_csv(index=False), "novamart_customers_filtered.csv", "text/csv")
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        # --- 3.1 Histogram: age distribution ---
        st.subheader("📊 Age Distribution")
        bin_size = st.slider("Bin width (years)", 1, 10, 3)
        fig = px.histogram(filtered, x="age", color="customer_segment", color_discrete_map=SEGMENT_COLORS,
                           nbins=int((filtered["age"].max() - filtered["age"].min()) / bin_size) or 1,
                           labels={"age": "Age", "count": "Customers"})
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # --- 3.2 Box plot: LTV by segment ---
        st.subheader("📦 Lifetime Value by Segment")
        show_points = st.checkbox("Show individual points")
        fig = px.box(filtered, x="customer_segment", y="lifetime_value", color="customer_segment", color_discrete_map=SEGMENT_COLORS,
                    points="all" if show_points else False, labels={"customer_segment": "", "lifetime_value": "Lifetime Value (₹)"})
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # --- 3.3 Violin plot: satisfaction by NPS category ---
    st.subheader("🎻 Satisfaction Score Distribution")
    split_by_channel = st.checkbox("Split by acquisition channel")
    if split_by_channel:
        fig = px.violin(filtered, x="nps_category", y="satisfaction_score", color="acquisition_channel", box=True,
                        color_discrete_map=ACQ_COLORS, category_orders={"nps_category": ["Promoter", "Passive", "Detractor"]},
                        labels={"satisfaction_score": "Satisfaction Score", "nps_category": ""})
    else:
        fig = px.violin(filtered, x="nps_category", y="satisfaction_score", color="nps_category", box=True,
                        color_discrete_map=NPS_COLORS, category_orders={"nps_category": ["Promoter", "Passive", "Detractor"]},
                        labels={"satisfaction_score": "Satisfaction Score", "nps_category": ""})
        fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    # --- 4.1 Scatter: income vs LTV ---
    st.subheader("🔵 Income vs Lifetime Value")
    show_trend = st.checkbox("Show trend line")
    fig = px.scatter(filtered, x="income", y="lifetime_value", color="customer_segment", size="total_purchases",
                     color_discrete_map=SEGMENT_COLORS, hover_data=["age", "tenure_months", "satisfaction_score"],
                     trendline="ols" if show_trend else None, trendline_scope="overall" if show_trend else None,
                     labels={"income": "Income (₹)", "lifetime_value": "Lifetime Value (₹)"})
    st.plotly_chart(fig, use_container_width=True)

    # --- 5.3 Sunburst: customer segmentation ---
    st.subheader("☀️ Customer Segmentation — Region → City Tier → Segment")
    fig = px.sunburst(filtered, path=["region", "city_tier", "customer_segment"],
                      color="customer_segment", color_discrete_map=SEGMENT_COLORS)
    fig.update_layout(height=550)
    st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# PAGE 4 — PRODUCT PERFORMANCE
# =============================================================================
def page_product_performance(data):
    st.title("📦 Product Performance")
    products = data["products"]

    col1, col2, col3 = st.columns(3)
    with col1:
        sel_cat = st.multiselect("Category", products["category"].unique(), default=list(products["category"].unique()))
    with col2:
        sel_reg = st.multiselect("Regions", products["region"].unique(), default=list(products["region"].unique()))
    with col3:
        year_choice = st.radio("Year", ["2023", "2024", "Both"], index=2, horizontal=True)
    filtered = products[products["category"].isin(sel_cat) & products["region"].isin(sel_reg)]
    if year_choice != "Both":
        filtered = filtered[filtered["year"] == int(year_choice)]
    st.markdown("---")

    # --- 5.2 Treemap: product hierarchy ---
    st.subheader("🌳 Product Sales Hierarchy")
    fig = px.treemap(filtered, path=["category", "subcategory", "product_name"], values="sales", color="profit_margin",
                     color_continuous_scale="Blues", title=None)
    fig.update_layout(height=550, coloraxis_colorbar=dict(title="Margin %"))
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("📊 Category Comparison")
        metric = st.selectbox("Metric", ["sales", "profit", "units_sold"], format_func=str.title, key="pr_metric")
        agg = filtered.groupby("category")[metric].sum().sort_values().reset_index()
        fig = px.bar(agg, x=metric, y="category", orientation="h", color="category", color_discrete_map=CATEGORY_COLORS,
                    labels={metric: metric.title(), "category": ""})
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("🗺️ Regional Product Performance")
        agg = filtered.groupby(["region", "category"])["sales"].sum().reset_index()
        fig = px.bar(agg, x="region", y="sales", color="category", barmode="group", color_discrete_map=CATEGORY_COLORS,
                    labels={"sales": "Sales (₹)", "region": ""})
        st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# PAGE 5 — GEOGRAPHIC ANALYSIS
# =============================================================================
def page_geographic_analysis(data):
    st.title("🗺️ Geographic Analysis")
    geo = data["geographic"]

    metric = st.selectbox("Select Metric to Display", ["total_revenue", "total_customers", "market_penetration", "yoy_growth", "customer_satisfaction"])

    st.subheader("📍 State-wise Performance")
    fig = px.scatter_geo(geo, lat="latitude", lon="longitude", size=metric, color=metric, hover_name="state",
                         color_continuous_scale="Blues", size_max=40,
                         hover_data=["region", "total_revenue", "total_customers", "store_count"],
                         scope="asia")
    fig.update_geos(center=dict(lat=20.5937, lon=78.9629), projection_scale=4, showland=True, landcolor="#f2f1ed",
                    showcountries=True, showsubunits=True)
    fig.update_layout(height=560)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("🏬 Store Footprint vs. Satisfaction")
    fig = px.scatter_geo(geo, lat="latitude", lon="longitude", size="store_count", color="customer_satisfaction",
                         hover_name="state", color_continuous_scale="Blues", size_max=40,
                         hover_data=["store_count", "customer_satisfaction", "avg_delivery_days"], scope="asia")
    fig.update_geos(center=dict(lat=20.5937, lon=78.9629), projection_scale=4, showland=True, landcolor="#f2f1ed")
    fig.update_layout(height=560)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📊 State-wise Metrics Table")
    st.dataframe(
        geo[["state", "region", "total_customers", "total_revenue", "market_penetration", "yoy_growth", "customer_satisfaction"]]
        .sort_values("total_revenue", ascending=False),
        use_container_width=True,
    )


# =============================================================================
# PAGE 6 — ATTRIBUTION & FUNNEL
# =============================================================================
def page_attribution_funnel(data):
    st.title("🎯 Attribution & Funnel Analysis")
    attribution, funnel, correlation, journey = data["attribution"], data["funnel"], data["correlation"], data["journey"]

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🍩 Channel Attribution")
        model = st.selectbox("Attribution Model", ["first_touch", "last_touch", "linear", "time_decay", "position_based"], format_func=lambda s: s.replace("_", " ").title())
        fig = px.pie(attribution, values=model, names="channel", hole=0.55, color="channel", color_discrete_map=CHANNEL_COLORS)
        fig.update_traces(textinfo="label+percent")
        fig.update_layout(annotations=[dict(text=f"{attribution[model].sum():.0f}%", showarrow=False, font_size=18)])
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("🔻 Conversion Funnel")
        fig = go.Figure(go.Funnel(y=funnel["stage"], x=funnel["visitors"],
                                  textinfo="value+percent initial+percent previous",
                                  marker=dict(color=CAT_SEQUENCE[: len(funnel)])))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("🔥 Metric Correlation Heatmap")
    fig = px.imshow(correlation, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    fig.update_layout(height=520)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("🔀 Customer Journey Flow (bonus: Sankey)")
    nodes, seen = [], set()
    for _, row in journey.iterrows():
        for tp in [row["touchpoint_1"], row["touchpoint_2"], row["touchpoint_3"], row["touchpoint_4"]]:
            if tp not in seen:
                seen.add(tp)
                nodes.append(tp)
    idx = {n: i for i, n in enumerate(nodes)}
    links = {}
    for _, row in journey.iterrows():
        for a, b in [("touchpoint_1", "touchpoint_2"), ("touchpoint_2", "touchpoint_3"), ("touchpoint_3", "touchpoint_4")]:
            key = (row[a], row[b])
            links[key] = links.get(key, 0) + row["customer_count"]
    fig = go.Figure(go.Sankey(
        node=dict(label=nodes, color=[CAT_SEQUENCE[i % len(CAT_SEQUENCE)] for i in range(len(nodes))], pad=16, thickness=16),
        link=dict(source=[idx[k[0]] for k in links], target=[idx[k[1]] for k in links], value=list(links.values())),
    ))
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# PAGE 7 — ML MODEL EVALUATION
# =============================================================================
def page_ml_evaluation(data):
    st.title("🤖 ML Model Evaluation")
    st.markdown("Lead Scoring Model Performance Analysis")

    leads, feature_imp, learning = data["leads"], data["feature_importance"], data["learning_curve"]

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📊 Confusion Matrix")
        threshold = st.slider("Classification Threshold", 0.0, 1.0, 0.5, 0.05)
        y_true = leads["actual_converted"]
        y_pred = (leads["predicted_probability"] >= threshold).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        cm_pct = cm / cm.sum() * 100
        text = np.array([[f"{cm[i,j]}\n({cm_pct[i,j]:.1f}%)" for j in range(2)] for i in range(2)])
        fig = go.Figure(go.Heatmap(z=cm, x=["Not Converted", "Converted"], y=["Not Converted", "Converted"],
                                   text=text, texttemplate="%{text}", colorscale="Blues", showscale=False))
        fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual", height=360)
        st.plotly_chart(fig, use_container_width=True)

        tn, fp, fn, tp = cm.ravel()
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        st.write(f"**Accuracy:** {accuracy:.3f} | **Precision:** {precision:.3f} | **Recall:** {recall:.3f} | **F1:** {f1:.3f}")

    with col2:
        st.subheader("📈 ROC & Precision-Recall")
        curve_type = st.radio("Curve", ["ROC", "Precision-Recall"], horizontal=True)
        if curve_type == "ROC":
            fpr, tpr, thresholds = roc_curve(leads["actual_converted"], leads["predicted_probability"])
            roc_auc = auc(fpr, tpr)
            j_scores = tpr - fpr
            best_idx = np.argmax(j_scores)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC = {roc_auc:.3f})", line=dict(color="#2a78d6", width=2)))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="#898781")))
            fig.add_trace(go.Scatter(x=[fpr[best_idx]], y=[tpr[best_idx]], mode="markers",
                                     name=f"Optimal (thr {thresholds[best_idx]:.2f})", marker=dict(color="#d03b3b", size=11, symbol="diamond")))
            fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", height=360)
        else:
            precision_arr, recall_arr, _ = precision_recall_curve(leads["actual_converted"], leads["predicted_probability"])
            fig = go.Figure(go.Scatter(x=recall_arr, y=precision_arr, mode="lines", name="Precision-Recall", line=dict(color="#eb6834", width=2)))
            fig.update_layout(xaxis_title="Recall", yaxis_title="Precision", height=360)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    col3, col4 = st.columns(2)
    with col3:
        st.subheader("🎯 Feature Importance")
        sort_dir = st.radio("Sort", ["High → Low", "Low → High"], horizontal=True)
        feature_imp_sorted = feature_imp.sort_values("importance", ascending=(sort_dir == "High → Low"))
        show_err = st.checkbox("Show error bars", value=True)
        fig = px.bar(feature_imp_sorted, x="importance", y="feature", orientation="h",
                    error_x="importance_std" if show_err else None,
                    labels={"importance": "Importance Score", "feature": ""})
        fig.update_traces(marker_color="#2a78d6")
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        st.subheader("📚 Learning Curve")
        show_bands = st.checkbox("Show confidence bands", value=True)
        fig = go.Figure()
        if show_bands:
            fig.add_trace(go.Scatter(x=list(learning["training_size"]) + list(learning["training_size"][::-1]),
                                     y=list(learning["train_score"] + learning["train_score_std"]) + list((learning["train_score"] - learning["train_score_std"])[::-1]),
                                     fill="toself", fillcolor="rgba(42,120,214,0.14)", line=dict(color="rgba(0,0,0,0)"), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=list(learning["training_size"]) + list(learning["training_size"][::-1]),
                                     y=list(learning["validation_score"] + learning["validation_score_std"]) + list((learning["validation_score"] - learning["validation_score_std"])[::-1]),
                                     fill="toself", fillcolor="rgba(27,175,122,0.14)", line=dict(color="rgba(0,0,0,0)"), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=learning["training_size"], y=learning["train_score"], mode="lines+markers", name="Training Score", line=dict(color="#2a78d6")))
        fig.add_trace(go.Scatter(x=learning["training_size"], y=learning["validation_score"], mode="lines+markers", name="Validation Score", line=dict(color="#1baf7a")))
        fig.update_layout(xaxis_title="Training Set Size", yaxis_title="Score", yaxis=dict(range=[0.4, 1.0]), height=360)
        st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# MAIN APP
# =============================================================================
def main():
    data = load_data()
    if data is None:
        st.stop()

    page = sidebar()
    pages = {
        "🏠 Executive Overview": page_executive_overview,
        "📈 Campaign Analytics": page_campaign_analytics,
        "👥 Customer Insights": page_customer_insights,
        "📦 Product Performance": page_product_performance,
        "🗺️ Geographic Analysis": page_geographic_analysis,
        "🎯 Attribution & Funnel": page_attribution_funnel,
        "🤖 ML Model Evaluation": page_ml_evaluation,
    }
    pages[page](data)


if __name__ == "__main__":
    main()
