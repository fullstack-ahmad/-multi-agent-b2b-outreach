import time
import streamlit as st
from google import genai
from google.genai import types
from google.genai.errors import APIError

# Page Configuration
st.set_page_config(page_title="B2B Outreach Multi-Agent", layout="wide")
st.title("Multi-Agent B2B Outreach Generator")

# Sidebar for API Key & Model Selection
with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("Google Gemini API Key", type="password")
    model_id = st.selectbox("Select Model", ["gemini-3.8-flash", "gemini-3.8-pro"])

# Helper function with automatic retry for 503 high-demand spikes
def run_agent(client, model: str, role_instruction: str, prompt: str, max_retries: int = 3) -> str:
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=role_instruction,
                    temperature=0.7,
                ),
            )
            return response.text
        except APIError as e:
            # Retry only on temporary server overload (503) or rate limits (429)
            if e.code in (503, 429) and attempt < max_retries - 1:
                wait_time = 2 ** (attempt + 1)  # Waits 2s, then 4s
                st.toast(f"Model busy (503). Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                raise e

# Main UI Inputs
col1, col2 = st.columns(2)
with col1:
    prospect_company = st.text_input("Prospect Company Name", placeholder="e.g., Acme Corp")
    prospect_role = st.text_input("Target Decision Maker", placeholder="e.g., VP of Engineering")
with col2:
    your_product = st.text_area("Your Product / Value Proposition", placeholder="Describe what you sell and the core problem it solves...")

if st.button("Generate Outreach Campaign", type="primary"):
    if not api_key:
        st.error("Please enter your Google Gemini API Key in the sidebar.")
    elif not prospect_company or not your_product:
        st.warning("Please fill in the prospect company and your product details.")
    else:
        try:
            client = genai.Client(api_key=api_key)

            with st.status("Running Multi-Agent Workflow...", expanded=True) as status:
                # Agent 1: Prospect Researcher
                st.write("🔍 **Agent 1 (Researcher):** Analyzing prospect profile & pain points...")
                research_prompt = f"Analyze {prospect_company} and what a {prospect_role} typically cares about regarding: {your_product}."
                research_output = run_agent(
                    client,
                    model_id,
                    "You are a B2B Market Researcher. Identify 3 likely business pain points and strategic priorities for the target prospect.",
                    research_prompt,
                )

                # Agent 2: Outreach Strategist
                st.write("🧠 **Agent 2 (Strategist):** Crafting personalization angle...")
                strategy_prompt = f"Based on this research:\n{research_output}\n\nCreate a value-driven outreach angle for {your_product}."
                strategy_output = run_agent(
                    client,
                    model_id,
                    "You are a B2B Sales Strategist. Create a high-converting hook and angle connecting the prospect's pain points to the user's solution.",
                    strategy_prompt,
                )

                # Agent 3: Cold Email Copywriter
                st.write("✍️ **Agent 3 (Copywriter):** Writing final email sequence...")
                copy_prompt = f"Using this strategy:\n{strategy_output}\n\nWrite a concise cold email and a 1-sentence LinkedIn connection note to the {prospect_role} at {prospect_company}."
                final_copy = run_agent(
                    client,
                    model_id,
                    "You are an expert B2B Copywriter. Write crisp, jargon-free, non-salesy outreach under 120 words.",
                    copy_prompt,
                )

                status.update(label="Outreach Campaign Ready!", state="complete", expanded=False)

            # Display Results
            tab1, tab2, tab3 = st.tabs(["Final Outreach Copy", "1. Research Brief", "2. Strategy Angle"])
            with tab1:
                st.markdown(final_copy)
            with tab2:
                st.markdown(research_output)
            with tab3:
                st.markdown(strategy_output)

        except Exception as e:
            st.error(f"API Error: {e}")
