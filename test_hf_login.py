import streamlit as st
import pandas as pd
import numpy as np
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

# LangChain imports
from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# -----------------------------------------------------------------
# PART 1: DATA AGGREGATION FUNCTION
# -----------------------------------------------------------------
def aggregate_financial_data(df_fact, df_dim):
    """
    Loads, merges, and aggregates financial data to a C-Suite level.
    """
    df_merged = pd.merge(df_fact, df_dim, on="metric_id", how="left")

    try:
        df_merged['reporting_date'] = pd.to_datetime(df_merged['reporting_date'], format='%d-%m-%Y')
    except ValueError as e:
        st.error(f"Error parsing date: {e}. Please check 'fact_period_comparision.csv' format.")
        return None

    latest_date = df_merged['reporting_date'].max()
    st.session_state['latest_date'] = latest_date.strftime('%B %Y')

    df_latest = df_merged[df_merged['reporting_date'] == latest_date].copy()

    df_agg = df_latest.groupby(
        ['metric_name', 'statement_type', 'category', 'aggregation_logic']
    ).agg(
        current_value_total=('current_value', 'sum'),
        prior_year_value_total=('prior_year_value', 'sum'),
        current_value_avg=('current_value', 'mean'),
        prior_year_value_avg=('prior_year_value', 'mean')
    ).reset_index()

    def apply_logic(row):
        logic = row['aggregation_logic']
        cat = row['category']
        if logic == 'AVERAGE':
            return row['current_value_avg'], row['prior_year_value_avg']
        elif logic == 'SUM':
            return row['current_value_total'], row['prior_year_value_total']
        elif logic == 'LAST_DAY_BALANCE':
            if cat == 'Asset':
                return row['current_value_total'], row['prior_year_value_total']
            elif cat == 'Solvency':
                return row['current_value_avg'], row['prior_year_value_avg']
        return row['current_value_total'], row['prior_year_value_total']

    df_agg[['current_value', 'prior_year_value']] = df_agg.apply(apply_logic, axis=1, result_type='expand')

    df_agg['yoy_change_per'] = (
        (df_agg['current_value'] - df_agg['prior_year_value']) / np.abs(df_agg['prior_year_value'])
    ) * 100
    df_agg['yoy_change_per'] = df_agg['yoy_change_per'].replace([np.inf, -np.inf], 0).fillna(0)

    def get_status(yoy):
        if yoy > 10: return "Strong Growth"
        elif yoy > 2: return "Minor Growth"
        elif yoy < -10: return "Major Decline"
        elif yoy < -2: return "Minor Decline"
        else: return "Stable"

    df_agg['narrative_status'] = df_agg['yoy_change_per'].apply(get_status)

    cols = ['metric_name', 'current_value', 'yoy_change_per', 'narrative_status', 'statement_type', 'category']
    df_final = df_agg[cols].copy()

    df_final['current_value'] = df_final['current_value'].round(2)
    df_final['yoy_change_per'] = df_final['yoy_change_per'].round(2)

    return df_final

# -----------------------------------------------------------------
# PART 2: LANGCHAIN + LOCAL MODEL LOADING (OFFLINE)
# -----------------------------------------------------------------
@st.cache_resource
def create_llm_chain():
    """
    Loads Hugging Face model from local folder and builds LangChain pipeline.
    """
    st.info("Loading AI model from local folder... Please wait...")

    model_path = "C:/Users/Raj/Models/phi-2"  # <--- Replace with your local Phi-2 folder path

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32)

    # Create Hugging Face pipeline
    hf_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        torch_dtype=torch.float32,
        device_map="auto",
        max_new_tokens=800
    )

    llm = HuggingFacePipeline(pipeline=hf_pipeline, model_kwargs={'temperature': 0.7})
    st.success("AI model loaded successfully ✅")

    # LangChain prompt template
    template = """You are an expert financial analyst writing a monthly performance summary for leadership.

**Instructions:**
1. Start with an overview of company performance.
2. Analyze by 'statement_type': Profit & Loss, Balance Sheet, Ratios.
3. For each metric, include its name, current value, and YoY %.
4. Use 'narrative_status' to describe trends (Strong Growth, Major Decline, etc.)
5. Interpret correctly:
   - 'Combined Ratio (%)': Decline = positive
   - 'Profit After Tax (PAT)': Growth = positive
   - 'Gross Written Premium (GWP)': Growth = positive
   - 'Solvency Ratio (x)': Growth = positive
   - 'Total Assets': Growth = positive
6. End with key risks and opportunities.

**Financial Data for {report_date}:**
{insights_json}

Write the executive summary in 3-5 paragraphs:
"""
    prompt = PromptTemplate(template=template, input_variables=["report_date", "insights_json"])
    output_parser = StrOutputParser()
    chain = prompt | llm | output_parser
    return chain

# -----------------------------------------------------------------
# PART 3: STREAMLIT APPLICATION
# -----------------------------------------------------------------
def main():
    st.set_page_config(layout="wide")
    st.title("🤖 Automated Financial Narrative Generator (LangChain + Phi-2 Offline)")

    try:
        llm_chain = create_llm_chain()
    except Exception as e:
        st.error(f"Failed to load AI model. Check local path. Error: {e}")
        return

    st.sidebar.header("1️⃣ Upload Financial Data Files")
    file_dim = st.sidebar.file_uploader("Upload `dim_financial_table.csv`", type="csv")
    file_fact = st.sidebar.file_uploader("Upload `fact_period_comparision.csv`", type="csv")

    if file_dim and file_fact:
        st.sidebar.success("✅ Files uploaded successfully.")
        st.sidebar.header("2️⃣ Generate Financial Report")

        if st.sidebar.button("Generate Executive Summary"):
            with st.spinner("Analyzing and generating narrative..."):
                df_dim = pd.read_csv(file_dim)
                df_fact = pd.read_csv(file_fact)

                df_insights = aggregate_financial_data(df_fact, df_dim)
                if df_insights is not None:
                    st.subheader("📊 Aggregated Financial Data")
                    st.dataframe(df_insights)

                    insights_json = df_insights.to_json(orient='records', indent=2)
                    report_date = st.session_state.get('latest_date', 'the latest reporting period')

                    input_dict = {"report_date": report_date, "insights_json": insights_json}

                    try:
                        st.info("🧠 Generating AI-driven executive summary (please wait)...")
                        narrative = llm_chain.invoke(input_dict)
                        st.subheader(f"📄 Executive Summary for {report_date}")
                        st.markdown(narrative)
                    except Exception as e:
                        st.error(f"❌ Error during text generation: {e}")
    else:
        st.info("📂 Please upload both CSV files to begin.")

if __name__ == "__main__":
    main()
