
import os
import json
import time
import pandas as pd
import streamlit as st

from google import genai
from google.genai import types
from pydantic import BaseModel, Field


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AutoPitch AI - Multi-Agent B2B Outreach",
    page_icon="🚀",
    layout="wide"
)

st.title("🚀 AutoPitch AI")
st.subheader("Autonomous Multi-Agent B2B Sales & Research System")

st.markdown("""
Find real companies, identify business opportunities,
and generate personalized sales emails using three AI agents.
""")


# =====================================================
# 2. GEMINI API CONFIGURATION
# =====================================================

def get_api_key():
    try:
        return (
            st.secrets.get("GEMINI_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
        )
    except Exception:
        return os.environ.get("GEMINI_API_KEY")


api_key = get_api_key()

if not api_key:
    st.error(
        "GEMINI_API_KEY is missing. "
        "Add your key in Streamlit Cloud → Settings → Secrets."
    )
    st.stop()


client = genai.Client(api_key=api_key)

# Use a model that supports Google Search Grounding.
MODEL = "gemini-2.5-flash"


# =====================================================
# 3. PYDANTIC DATA SCHEMAS
# =====================================================

class CompanyLead(BaseModel):
    company_name: str = Field(
        description="Real company name"
    )

    website_or_link: str = Field(
        description="Official company website or verified source URL"
    )

    what_they_do: str = Field(
        description="Short description of the company's business"
    )


class LeadList(BaseModel):
    leads: list[CompanyLead]


class OutreachPackage(BaseModel):
    pain_point: str = Field(
        description="One specific operational problem or AI opportunity"
    )

    email_subject: str = Field(
        description="Personalized professional email subject"
    )

    cold_email: str = Field(
        description="Polite personalized B2B email under 100 words"
    )


# =====================================================
# 4. AGENT 1: MARKET RESEARCHER
# GOOGLE SEARCH GROUNDING
# =====================================================

def researcher_agent(target_niche):

    st.write(
        "🕵️ Agent 1: Searching Google for real companies..."
    )

    search_prompt = f"""
    You are a professional B2B market researcher.

    Find real, currently existing companies matching:

    Industry and Location: {target_niche}

    Search the public web using Google Search.

    Requirements:
    1. Find up to 3 distinct companies.
    2. Prefer official company websites.
    3. Verify that each company matches the requested industry
       and location.
    4. Collect the company name, website and business description.
    5. Do not invent company names, websites or information.
    6. If fewer than 3 suitable companies exist, return fewer.
    7. Only use information supported by your search results.

    Return a clear research summary with source URLs.
    """

    # Google Search Grounding
    search_response = client.models.generate_content(
        model=MODEL,
        contents=search_prompt,
        config=types.GenerateContentConfig(
            tools=[
                types.Tool(
                    google_search=types.GoogleSearch()
                )
            ],
            temperature=0.1
        )
    )

    search_context = search_response.text or ""

    if not search_context.strip():
        raise ValueError(
            "Google Search did not return any research results."
        )

    # Extract grounding sources
    grounding_sources = []

    try:
        metadata = search_response.candidates[0].grounding_metadata

        for chunk in (metadata.grounding_chunks or []):
            web_source = getattr(chunk, "web", None)

            if web_source:
                grounding_sources.append({
                    "title": web_source.title or "Web source",
                    "url": web_source.uri
                })

        # Display Google's required Search Suggestions
        search_entry = getattr(
            metadata, "search_entry_point", None
        )

        if search_entry and search_entry.rendered_content:
            st.markdown(
                search_entry.rendered_content,
                unsafe_allow_html=True
            )

    except (AttributeError, IndexError, TypeError):
        pass

    # Second Gemini request: Convert research into structured data.
    # This request does not use a search tool.

    extraction_prompt = f"""
    Extract up to 3 real, distinct companies from this research.

    Requested niche: {target_niche}

    Research:
    {search_context}

    Verified search sources:
    {json.dumps(grounding_sources, ensure_ascii=False)}

    Rules:
    - Only include companies explicitly supported by the research.
    - Never invent company names or URLs.
    - Prefer official websites when available in the research.
    - If an official website cannot be verified, use a relevant
      source URL from the research.
    - Return fewer than 3 if fewer suitable companies are found.
    """

    structured_response = client.models.generate_content(
        model=MODEL,
        contents=extraction_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=LeadList,
            temperature=0.1
        )
    )

    leads = structured_response.parsed

    if leads is None:
        raise ValueError(
            "Gemini could not convert research into company records."
        )

    return leads.leads, grounding_sources


# =====================================================
# 5. AGENTS 2 & 3: ANALYST + COPYWRITER
# =====================================================

def strategist_copywriter_agent(lead, my_service):

    prompt = f"""
    You are two specialized B2B AI agents working together.

    AGENT 2 - BUSINESS ANALYST

    Analyze the following company:

    Company: {lead.company_name}
    Website: {lead.website_or_link}
    Business: {lead.what_they_do}

    Identify ONE realistic operational problem or opportunity
    where AI automation could help this business.

    Do not present an unverified assumption as a confirmed fact.
    Describe it as a potential opportunity if necessary.

    AGENT 3 - SALES COPYWRITER

    Write a professional, personalized cold email.

    Our Service:
    {my_service}

    Email requirements:
    1. Address the company's business context.
    2. Explain how our service could help.
    3. Keep the email under 100 words.
    4. Use polite and natural English.
    5. Offer a quick 10-minute demonstration.
    6. Avoid generic or exaggerated promises.

    Return the pain point, email subject and complete email.
    """

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=OutreachPackage,
            temperature=0.4
        )
    )

    if response.parsed is None:
        raise ValueError(
            f"Could not generate outreach for {lead.company_name}"
        )

    return response.parsed


# =====================================================
# 6. SIDEBAR: CAMPAIGN SETTINGS
# =====================================================

with st.sidebar:

    st.header("🎯 Campaign Settings")

    niche = st.text_input(
        "Target Industry & Location",
        value="IT firms in Islamabad"
    )

    service = st.text_area(
        "Your Service / Product Offering",
        value=(
            "Custom AI Agents and Workflow Automation "
            "to reduce manual operations and improve "
            "business productivity."
        ),
        height=140
    )

    start_btn = st.button(
        "🚀 Launch Multi-Agent Campaign",
        type="primary",
        use_container_width=True
    )


# =====================================================
# 7. RUN THE COMPLETE MULTI-AGENT WORKFLOW
# =====================================================

if start_btn:

    if not niche.strip() or not service.strip():

        st.warning(
            "Please enter both an industry/location "
            "and your service offering."
        )

        st.stop()

    campaign_rows = []

    try:

        with st.status(
            "🤖 Starting your AI research team...",
            expanded=True
        ) as status:

            # Agent 1
            st.write(
                "🕵️ Agent 1: Researching companies using Google Search..."
            )

            leads, sources = researcher_agent(niche)

            if not leads:

                status.update(
                    label="No matching companies found.",
                    state="error"
                )

                st.warning(
                    "No suitable companies were found. "
                    "Try a more specific or broader search."
                )

                st.stop()

            st.success(
                f"Found {len(leads)} company records."
            )

            # Agents 2 and 3
            for idx, lead in enumerate(leads, 1):

                st.write(
                    f"🧠 Agents 2 & 3: Analyzing "
                    f"{lead.company_name} ({idx}/{len(leads)})..."
                )

                pitch = strategist_copywriter_agent(
                    lead,
                    service
                )

                campaign_rows.append({

                    "Company Name": lead.company_name,

                    "Website": lead.website_or_link,

                    "Business Summary": lead.what_they_do,

                    "Identified Pain Point": pitch.pain_point,

                    "Email Subject": pitch.email_subject,

                    "Cold Email": pitch.cold_email

                })

                # Small delay between API requests
                time.sleep(1)

            status.update(
                label="✅ Campaign successfully generated!",
                state="complete",
                expanded=False
            )

    except Exception as e:

        st.error(
            f"Campaign failed: {str(e)}"
        )

        st.info(
            "Check your Gemini API quota, model availability, "
            "API key and Streamlit application logs."
        )

        st.stop()


    # =================================================
    # 8. DISPLAY RESULTS
    # =================================================

    df = pd.DataFrame(campaign_rows)

    st.header("📊 Campaign Results")

    st.metric(
        "Companies Researched",
        len(df)
    )

    st.divider()

    for index, row in df.iterrows():

        with st.expander(
            f"🏢 {row['Company Name']} — {row['Email Subject']}",
            expanded=True
        ):

            st.markdown(
                f"**🌐 Website:** [{row['Website']}]"
                f"({row['Website']})"
            )

            st.markdown(
                f"**📋 Business Summary:** "
                f"{row['Business Summary']}"
            )

            st.info(
                f"🎯 Potential Business Opportunity:\n\n"
                f"{row['Identified Pain Point']}"
            )

            st.markdown("### ✉️ Personalized Cold Email")

            st.text_input(
                "Email Subject",
                value=row["Email Subject"],
                key=f"subject_{index}"
            )

            st.text_area(
                "Email Body",
                value=row["Cold Email"],
                height=170,
                key=f"email_{index}"
            )

    # =================================================
    # 9. GOOGLE SEARCH SOURCES
    # =================================================

    if sources:

        with st.expander("🔎 Google Search Sources"):

            for source in sources:

                if source["url"]:

                    st.markdown(
                        f"- [{source['title']}]({source['url']})"
                    )

    # =================================================
    # 10. CSV DOWNLOAD
    # =================================================

    st.divider()

    st.subheader("📥 Export Your Campaign")

    csv_data = df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Full Campaign (CSV)",
        data=csv_data,
        file_name="autopitch_ai_campaign.csv",
        mime="text/csv",
        type="primary"
    )

    st.success(
        "Your AutoPitch AI campaign is ready!"
    )
