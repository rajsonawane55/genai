import streamlit as st
import pandas as pd
import numpy as np
from transformers import pipeline
from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import torch
import os

# -----------------------------------------------------------------
# 1️⃣  Data aggregation
# -----------------------------------------------------------------
def aggregate_financial_data(df_fact, df_dim):
    df_merged = pd.merge(df_fact, df_dim, on="metric_id", how="left")
    df_merged['reporting_date'] = pd.to_datetime(df_merged['reporting_date'], format='%d-%m-%Y')
    latest_date = df_merged['reporting_date'].max()
    st.session_state['latest_date'] = latest_date.strftime('%B %Y')
    df_latest = df_merged[df_merged['reporting_date'] == latest_date].copy()

    df_agg = df_latest.groupby(
        ['metric_name','statement_type','category','aggregation_logic']
    ).agg(
        current_value=('current_value','sum'),
        prior_year_value=('prior_year_value','sum')
    ).reset_index()

    df_agg['yoy_change_per'] = (
        (df_agg['current_value'] - df_agg['prior_year_value']) /
        np.abs(df_agg['prior_year_value'])
    ) * 100
    df_agg['yoy_change_per'] = df_agg['yoy_change_per'].replace([np.inf, -np.inf], 0).fillna(0)

    def trend(v):
        if v > 10: return "Strong Growth"
        if v > 2: return "Minor Growth"
        if v < -10: return "Major Decline"
        if v < -2: return "Minor Decline"
        return "Stable"

    df_agg['narrative_status'] = df_agg['yoy_change_per'].apply(trend)
    df_agg['current_value'] = df_agg['current_value'].round(2)
    df_agg['yoy_change_per'] = df_agg['yoy_change_per'].round(2)
    return df_agg[['metric_name','current_value','yoy_change_per','narrative_status','statement_type','category']]


# -----------------------------------------------------------------
# 2️⃣  Load local Phi-2 model
# -----------------------------------------------------------------
@st.cache_resource
def create_llm_chain():
    st.info("💻 Loading local Phi-2 model... Please wait...")

    model_path = r"C:\Users\hp\Models\phi-2"  # local folder path

    # Load the model pipeline locally
    hf_pipeline = pipeline(
        "text-generation",
        model=model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    llm = HuggingFacePipeline(pipeline=hf_pipeline, model_kwargs={'temperature': 0.7})
    st.success("✅ Local Phi-2 model loaded successfully.")

    template = """You are an expert financial analyst writing an executive summary for senior leadership.
Analyze the following data for {report_date}. Group by statement_type, highlight trends using 'narrative_status',
and conclude with risks or opportunities.

Financial data:
{insights_json}

Generate a concise, professional summary."""
    prompt = PromptTemplate(template=template, input_variables=["report_date","insights_json"])
    output_parser = StrOutputParser()
    return prompt | llm | output_parser


# -----------------------------------------------------------------
# 3️⃣  Streamlit app
# -----------------------------------------------------------------
def main():
    st.set_page_config(layout="wide")
    st.title("🤖 Automated Financial Narrative Generator (Offline Phi-2)")

    try:
        llm_chain = create_llm_chain()
    except Exception as e:
        st.error(f"❌ Failed to load local model: {e}")
        return

    st.sidebar.header("Upload Financial Data")
    file_dim = st.sidebar.file_uploader("Upload `dim_financial_table.csv`", type="csv")
    file_fact = st.sidebar.file_uploader("Upload `fact_period_comparision.csv`", type="csv")

    if file_dim and file_fact:
        st.sidebar.success("✅ Files uploaded.")
        if st.sidebar.button("Generate Report"):
            with st.spinner("Analyzing data..."):
                df_dim = pd.read_csv(file_dim)
                df_fact = pd.read_csv(file_fact)
                df = aggregate_financial_data(df_fact, df_dim)
                st.subheader("📊 Aggregated Financial Insights")
                st.dataframe(df)

                insights_json = df.head(10).to_json(orient='records', indent=2)
                report_date = st.session_state.get('latest_date', 'latest period')

                st.info("🧠 Generating narrative with Phi-2...")
                try:
                    narrative = llm_chain.invoke({
                        "report_date": report_date,
                        "insights_json": insights_json
                    })
                    st.subheader(f"📄 Executive Summary for {report_date}")
                    st.markdown(narrative)
                except Exception as e:
                    st.error(f"❌ Error during narrative generation: {e}")
    else:
        st.info("📂 Please upload both CSV files to begin.")


if __name__ == "__main__":
    main()
