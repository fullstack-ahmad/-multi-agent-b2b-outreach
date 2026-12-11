import os
import time
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from ddgs import DDGS

# 1. Page Setup
st.set_page_config(page_title="AutoPitch AI - Multi-Agent B2B Outreach", page_icon="🚀", layout="wide")
st.title("🚀 AutoPitch AI — Autonomous Multi-Agent B2B Sales System")
st.markdown("Enter your target niche and service. Three specialized AI agents will research live companies, diagnose pain points, and write personalized outreach emails.")

# 2. Initialize Gemini Client
api_key = st.secrets.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY")
if not api_key:
    st.error("⚠️ GEMINI_API_KEY is missing. Add it in Streamlit App Settings -> Secrets.")
    st.stop()

client = genai.Client(api_key=api_key)

# 3. Structured Schemas for Agent Handoffs
class CompanyLead(BaseModel):
    company_name: str = Field(description="Name of the company")
    website_or_link: str = Field(description="URL or source link found")
    what_they_do: str = Field(description="1-sentence summary of their core business")

class LeadList(BaseModel):
    leads: list[CompanyLead] = Field(description="List of 3 distinct real companies found")

class OutreachPackage(BaseModel):
    pain_point: str = Field(description="Specific business problem or AI opportunity for this company")
    email_subject: str = Field(description="Catchy, personalized cold email subject line")
    cold_email: str = Field(description="Short, persuasive 100-word B2B outreach email")

# 4. Agent 1: Market Researcher
def researcher_agent(target_niche: str) -> list[CompanyLead]:
    raw_results = DDGS().text(target_niche, max_results=6)
    if not raw_results:
        return []
    search_context = "\n".join([f"- {r['title']} ({r['href']}): {r['body']}" for r in raw_results])

    prompt = f"""
    You are a B2B Market Researcher. Extract 3 real, distinct companies from the search results below matching: '{target_niche}'.
    
    Search Results:
    {search_context}
    """
    res = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=LeadList,
            temperature=0.1
        )
    )
    return res.parsed.leads

# 5. Agents 2 & 3: Strategist + Sales Copywriter
def strategist_copywriter_agent(lead: CompanyLead, my_service: str) -> OutreachPackage:
    prompt = f"""
    You are a Senior B2B Sales Strategist and Copywriter.
    1. Analyze this company and identify 1 specific operational pain point they likely face.
    2. Write a short, polite, personalized cold email (under 100 words) offering a quick 10-minute demo of our service.

    Target Company: {lead.company_name}
    Business Summary: {lead.what_they_do}
    Our Service Offering: {my_service}
    """
    res = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=OutreachPackage,
            temperature=0.4
        )
    )
    return res.parsed

# 6. User Interface
with st.sidebar:
    st.header("🎯 Campaign Settings")
    niche = st.text_input("Target Industry & Location", value="Top software houses in Lahore")
    service = st.text_area(
        "Your Service / Product Offering",
        value="Custom AI Agents & Workflow Automation that save 20+ hours/week on customer support and data entry.",
        height=120
    )
    start_btn = st.button("🚀 Launch Multi-Agent Campaign", type="primary", use_container_width=True)

if start_btn:
    if not niche.strip() or not service.strip():
        st.warning("Please enter both a target niche and your service offering.")
    else:
        with st.status("🤖 Orchestrating Multi-Agent Team...", expanded=True) as status:
            st.write("🕵️ **Agent 1 (Researcher):** Searching live web for target companies...")
            leads = researcher_agent(niche)
            
            if not leads:
                status.update(label="No companies found. Try a broader search term.", state="error")
                st.stop()

            campaign_rows = []
            for idx, lead in enumerate(leads, 1):
                st.write(f"🧠 **Agents 2 & 3 (Analyst & Copywriter):** Analyzing **{lead.company_name}** ({idx}/{len(leads)})...")
                pitch = strategist_copywriter_agent(lead, service)
                campaign_rows.append({
                    "Company Name": lead.company_name,
                    "Website": lead.website_or_link,
                    "Business Summary": lead.what_they_do,
                    "Identified Pain Point": pitch.pain_point,
                    "Email Subject": pitch.email_subject,
                    "Cold Email": pitch.cold_email
                })
                time.sleep(2)
            
            status.update(label="✅ Campaign Ready! All 3 agents finished.", state="complete", expanded=False)

        df = pd.DataFrame(campaign_rows)
        
        # Display Interactive Pitch Cards
        for _, row in df.iterrows():
            with st.expander(f"🏢 {row['Company Name']} — {row['Email Subject']}", expanded=True):
                st.markdown(f"**🔗 Source:** [{row['Website']}]({row['Website']})")
                st.markdown(f"**📋 About:** {row['Business Summary']}")
                st.info(f"**🎯 Identified Pain Point:** {row['Identified Pain Point']}")
                st.text_area("✉️ Ready-to-Send Personalized Email:", value=row['Cold Email'], height=150, key=row['Company Name'])

        # CSV Export Button
        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Full Campaign Sheet (CSV)",
            data=csv_data,
            file_name="b2b_outreach_leads.csv",
            mime="text/csv",
            type="primary"
        )
