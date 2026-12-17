import io
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="PyData Studio | Automated Data Analyzer",
    page_icon="📊",
    layout="wide",
)

# --- Helper: Generate Sample Dataset ---
@st.cache_data
def load_sample_data() -> pd.DataFrame:
    np.random.seed(42)
    n = 200
    regions = np.random.choice(["North", "South", "East", "West"], n)
    categories = np.random.choice(["Electronics", "Clothing", "Home & Kitchen", "Books"], n)
    dates = pd.date_range(start="2025-01-01", periods=n, freq="D")
    units = np.random.randint(1, 25, n).astype(float)
    price = np.round(np.random.uniform(15.0, 450.0, n), 2)
    revenue = np.round(units * price, 2)

    df = pd.DataFrame(
        {
            "OrderDate": dates,
            "Region": regions,
            "Category": categories,
            "UnitsSold": units,
            "UnitPrice": price,
            "Revenue": revenue,
            "CustomerRating": np.round(np.random.uniform(2.5, 5.0, n), 1),
        }
    )
    # Intentionally inject missing values & duplicates to showcase cleaning
    df.loc[[5, 19, 42, 88], "CustomerRating"] = np.nan
    df.loc[[12, 67], "UnitsSold"] = np.nan
    df = pd.concat([df, df.iloc[[0, 1, 2]]], ignore_index=True)
    return df


# --- Helper: Build Markdown / Text Analysis Report ---
def generate_report(df_raw: pd.DataFrame, df_clean: pd.DataFrame, actions: list[str]) -> str:
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    lines = [
        "# Automated Data Analysis Report",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 1. Dataset Overview",
        f"- **Raw Shape:** {df_raw.shape[0]} rows × {df_raw.shape[1]} columns",
        f"- **Cleaned Shape:** {df_clean.shape[0]} rows × {df_clean.shape[1]} columns",
        f"- **Remaining Missing Values:** {int(df_clean.isna().sum().sum())}",
        f"- **Remaining Duplicates:** {int(df_clean.duplicated().sum())}",
        "",
        "## 2. Cleaning Actions Applied",
    ]
    if actions:
        lines.extend([f"- {a}" for a in actions])
    else:
        lines.append("- No cleaning actions applied.")

    lines.append("\n## 3. Summary Statistics (Numeric Columns)")
    if numeric_cols:
        desc = df_clean[numeric_cols].describe().round(2)
        lines.append(desc.to_markdown())
    else:
        lines.append("No numeric columns detected.")

    return "\n".join(lines)


# --- Sidebar: Data Loading ---
st.sidebar.title("PyData Studio")
st.sidebar.caption("Load → Clean → Analyze → Report")

data_source = st.sidebar.radio(
    "1. Choose Dataset Source",
    ["Use Sample Sales Dataset", "Upload CSV / Excel"],
)

df_raw = None
if data_source == "Use Sample Sales Dataset":
    df_raw = load_sample_data()
else:
    uploaded = st.sidebar.file_uploader("Upload CSV or XLSX", type=["csv", "xlsx"])
    if uploaded is not None:
        if uploaded.name.endswith(".csv"):
            df_raw = pd.read_csv(uploaded)
        else:
            df_raw = pd.read_excel(uploaded)

if df_raw is None:
    st.info("Upload a CSV or Excel file from the sidebar, or select the sample dataset to begin.")
    st.stop()

# --- Main Header ---
st.title("📊 Python Data Analysis Application")
st.markdown("End-to-end **Dataset Loading, Cleaning, Exploratory Analysis, and Report Generation**.")

# --- Tabs ---
tab_data, tab_clean, tab_analyze, tab_report = st.tabs(
    ["1. Dataset Preview", "2. Data Cleaning", "3. Analysis & Charts", "4. Report Generation"]
)

# --- Cleaning Logic (State-free pipeline driven by Tab 2 controls) ---
cleaning_actions: list[str] = []
df_clean = df_raw.copy()

with tab_clean:
    st.subheader("Data Quality Audit & Cleaning Controls")
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Total Rows", df_raw.shape[0])
    col_b.metric("Missing Cells", int(df_raw.isna().sum().sum()))
    col_c.metric("Duplicate Rows", int(df_raw.duplicated().sum()))

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        drop_dups = st.checkbox("Remove duplicate rows", value=True)
        missing_strategy = st.selectbox(
            "Handle missing values",
            [
                "Keep as-is",
                "Drop rows with missing values",
                "Fill numeric with median & categorical with mode",
                "Fill numeric with mean & categorical with 'Unknown'",
            ],
            index=2,
        )
    with c2:
        strip_strings = st.checkbox("Trim whitespace in text columns", value=True)
        outlier_clip = st.checkbox("Cap numeric outliers (IQR method)", value=False)

    if drop_dups:
        before = len(df_clean)
        df_clean = df_clean.drop_duplicates()
        removed = before - len(df_clean)
        cleaning_actions.append(f"Removed {removed} duplicate rows.")

    if strip_strings:
        str_cols = df_clean.select_dtypes(include=["object"]).columns
        for col in str_cols:
            df_clean[col] = df_clean[col].astype(str).str.strip()
        if len(str_cols) > 0:
            cleaning_actions.append(f"Trimmed whitespace on {len(str_cols)} text column(s).")

    if missing_strategy == "Drop rows with missing values":
        before = len(df_clean)
        df_clean = df_clean.dropna()
        cleaning_actions.append(f"Dropped {before - len(df_clean)} rows containing NaN.")
    elif missing_strategy == "Fill numeric with median & categorical with mode":
        for col in df_clean.select_dtypes(include=[np.number]).columns:
            if df_clean[col].isna().any():
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())
        for col in df_clean.select_dtypes(exclude=[np.number]).columns:
            if df_clean[col].isna().any():
                mode_val = df_clean[col].mode()
                df_clean[col] = df_clean[col].fillna(mode_val.iloc[0] if not mode_val.empty else "Unknown")
        cleaning_actions.append("Imputed missing values (median for numeric, mode for categorical).")
    elif missing_strategy == "Fill numeric with mean & categorical with 'Unknown'":
        for col in df_clean.select_dtypes(include=[np.number]).columns:
            if df_clean[col].isna().any():
                df_clean[col] = df_clean[col].fillna(df_clean[col].mean())
        for col in df_clean.select_dtypes(exclude=[np.number]).columns:
            df_clean[col] = df_clean[col].fillna("Unknown")
        cleaning_actions.append("Imputed missing values (mean for numeric, 'Unknown' for categorical).")

    if outlier_clip:
        num_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in num_cols:
            q1, q3 = df_clean[col].quantile(0.25), df_clean[col].quantile(0.75)
            iqr = q3 - q1
            df_clean[col] = df_clean[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        cleaning_actions.append("Clipped numeric outliers using the 1.5×IQR rule.")

    st.success(f"Cleaned Dataset Ready: **{df_clean.shape[0]} rows × {df_clean.shape[1]} columns**")
    st.dataframe(df_clean.head(20), use_container_width=True)

with tab_data:
    st.subheader("Raw Dataset Overview")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows", df_raw.shape[0])
    m2.metric("Columns", df_raw.shape[1])
    m3.metric("Numeric Cols", len(df_raw.select_dtypes(include=[np.number]).columns))
    m4.metric("Missing Cells", int(df_raw.isna().sum().sum()))
    st.dataframe(df_raw.head(50), use_container_width=True)

    with st.expander("View Column Data Types & Null Counts"):
        schema_df = pd.DataFrame(
            {
                "Column": df_raw.columns,
                "Dtype": df_raw.dtypes.astype(str).values,
                "Non-Null": df_raw.notna().sum().values,
                "Missing": df_raw.isna().sum().values,
                "Unique": df_raw.nunique().values,
            }
        )
        st.dataframe(schema_df, use_container_width=True)

with tab_analyze:
    st.subheader("Exploratory Data Analysis & Interactive Charts")
    num_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df_clean.select_dtypes(exclude=[np.number, "datetime64[ns]"]).columns.tolist()

    if num_cols:
        st.markdown("#### Descriptive Statistics")
        st.dataframe(df_clean[num_cols].describe().round(2), use_container_width=True)

        c_left, c_right = st.columns(2)
        with c_left:
            hist_col = st.selectbox("Distribution (Histogram)", num_cols, index=0)
            fig_hist = px.histogram(df_clean, x=hist_col, nbins=25, title=f"Distribution of {hist_col}")
            st.plotly_chart(fig_hist, use_container_width=True)

        with c_right:
            if cat_cols:
                group_col = st.selectbox("Group by (Category)", cat_cols, index=0)
                val_col = st.selectbox("Aggregate Metric (Mean)", num_cols, index=min(1, len(num_cols) - 1))
                grouped = df_clean.groupby(group_col, as_index=False)[val_col].mean()
                fig_bar = px.bar(grouped, x=group_col, y=val_col, title=f"Average {val_col} by {group_col}")
                st.plotly_chart(fig_bar, use_container_width=True)

        if len(num_cols) >= 2:
            st.markdown("#### Correlation Matrix")
            corr = df_clean[num_cols].corr().round(2)
            fig_corr = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale="RdBu_r")
            st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.warning("No numeric columns found for statistical charts.")

with tab_report:
    st.subheader("Automated Report Generation & Export")
    report_md = generate_report(df_raw, df_clean, cleaning_actions)
    st.markdown(report_md)

    st.divider()
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="📥 Download Cleaned Dataset (CSV)",
            data=df_clean.to_csv(index=False).encode("utf-8"),
            file_name="cleaned_dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label="📄 Download Analysis Report (Markdown)",
            data=report_md.encode("utf-8"),
            file_name="data_analysis_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
