
import os
import time
import pandas as pd
import streamlit as st

from google import genai
from pydantic import BaseModel, Field


# --------------------------------------------------
# APP CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AutoPitch AI",
    page_icon="🚀",
    layout="wide"
)

MODEL_NAME = "gemini-3.5-flash-lite"


# --------------------------------------------------
# API KEY AND CLIENT
# --------------------------------------------------

def get_api_key():
    try:
        return st.secrets.get("GEMINI_API_KEY") or os.getenv(
            "GEMINI_API_KEY"
        )
    except Exception:
        return os.getenv("GEMINI_API_KEY")


api_key = get_api_key()

if not api_key:
    st.error(
        "Gemini API key not found. "
        "Add GEMINI_API_KEY to Streamlit Secrets."
    )
    st.stop()


@st.cache_resource
def get_client(key):
    return genai.Client(
        enterprise=True,
        api_key=key
    )


client = get_client(api_key)


# --------------------------------------------------
# DATA MODELS
# --------------------------------------------------

class CompanyLead(BaseModel):
    company_name: str = Field(
        description="Company's real name"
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
    pain_point: str
    email_subject: str
    cold_email: str


# --------------------------------------------------
# AGENT 1: RESEARCHER
# --------------------------------------------------

def researcher_agent(target_niche):

    prompt = f"""
    You are a professional B2B market research agent.

    Research real companies matching this target:

    {target_niche}

    Find up to 5 relevant companies.

    Requirements:
    1. Search the live web.
    2. Find real existing companies.
    3. Prefer official company websites.
    4. Do not invent company names or websites.
    5. Provide a short factual description of each company.
    6. If you cannot verify a company, do not include it.
    7. Return clear research notes with company names and URLs.
    """

    response = client.interactions.create(
        model=MODEL_NAME,
        input=prompt,
        tools=[
            {"type": "google_search"}
        ]
    )

    research_text = response.output_text

    if not research_text:
        raise ValueError(
            "Researcher agent returned an empty response."
        )

    # Extract grounded web citations
    sources = []

    for step in response.steps or []:
        if step.type == "model_output":
            for content in step.content or []:
                annotations = getattr(
                    content,
                    "annotations",
                    None
                ) or []

                for annotation in annotations:
                    if annotation.type == "url_citation":
                        source = {
                            "title": annotation.title,
                            "url": annotation.url
                        }

                        if source not in sources:
                            sources.append(source)

    # Convert research notes into structured company records
    extraction_prompt = f"""
    Convert the following research into structured company records.

    Research:
    {research_text}

    Verified source URLs:
    {sources}

    Return up to 5 real companies.

    Do not invent missing information.
    Use an empty string if a website cannot be verified.
    """

    structured_response = client.interactions.create(
        model=MODEL_NAME,
        input=extraction_prompt,
        response_format=LeadList.model_json_schema()
    )

    leads = LeadList.model_validate_json(
        structured_response.output_text
    )

    return leads.leads, sources


# --------------------------------------------------
# AGENT 2: STRATEGIST + COPYWRITER
# --------------------------------------------------

def strategist_copywriter_agent(lead, my_service):

    prompt = f"""
    You are an expert B2B sales strategist and cold email copywriter.

    COMPANY:
    {lead.company_name}

    WEBSITE:
    {lead.website_or_link}

    BUSINESS DESCRIPTION:
    {lead.what_they_do}

    OUR SERVICE:
    {my_service}

    Your tasks:

    1. Identify one realistic business problem this company
       might face that our service could help solve.

    2. Do not pretend that an unverified problem is a known fact.
       Describe it as a potential opportunity.

    3. Write a personalized professional cold email.

    4. Keep the email under 100 words.

    5. Avoid exaggerated promises and generic marketing language.

    Return:
    - pain_point
    - email_subject
    - cold_email
    """

    response = client.interactions.create(
        model=MODEL_NAME,
        input=prompt,
        response_format=OutreachPackage.model_json_schema()
    )

    return OutreachPackage.model_validate_json(
        response.output_text
    )


# --------------------------------------------------
# STREAMLIT USER INTERFACE
# --------------------------------------------------

st.title("🚀 AutoPitch AI")
st.subheader(
    "Autonomous Multi-Agent B2B Sales Outreach System"
)

st.write(
    "Find potential business leads, analyze their opportunities, "
    "and generate personalized cold emails."
)

st.divider()

# Sidebar
st.sidebar.header("Campaign Settings")

target_niche = st.sidebar.text_input(
    "Target Industry and Location",
    value="IT firms in Islamabad"
)

my_service = st.sidebar.text_area(
    "Your Product or Service",
    value=(
        "Custom AI Agents and Workflow Automation "
        "to reduce manual operations and improve "
        "business productivity."
    ),
    height=130
)

start_campaign = st.button(
    "🚀 Start Campaign",
    type="primary",
    use_container_width=True
)


# --------------------------------------------------
# RUN CAMPAIGN
# --------------------------------------------------

if start_campaign:

    if not target_niche.strip():
        st.warning("Please enter your target industry.")
        st.stop()

    if not my_service.strip():
        st.warning("Please describe your service.")
        st.stop()

    all_results = []
    all_sources = []

    try:
        with st.status(
            "AutoPitch AI agents are working...",
            expanded=True
        ) as status:

            st.write("🔎 Researcher Agent: Searching for companies...")

            leads, all_sources = researcher_agent(
                target_niche
            )

            if not leads:
                status.update(
                    label="No verified leads found.",
                    state="error"
                )
                st.warning(
                    "No suitable companies were found. "
                    "Try a different industry or location."
                )
                st.stop()

            st.write(
                f"✅ Researcher found {len(leads)} potential leads."
            )

            for index, lead in enumerate(leads, start=1):

                st.write(
                    f"🧠 Strategist and Copywriter: "
                    f"Preparing lead {index}/{len(leads)}..."
                )

                outreach = strategist_copywriter_agent(
                    lead,
                    my_service
                )

                all_results.append({
                    "Company": lead.company_name,
                    "Website": lead.website_or_link,
                    "Business Description": lead.what_they_do,
                    "Potential Pain Point": outreach.pain_point,
                    "Email Subject": outreach.email_subject,
                    "Cold Email": outreach.cold_email
                })

                # Small delay between requests
                if index < len(leads):
                    time.sleep(1)

            status.update(
                label="Campaign completed successfully!",
                state="complete"
            )

    except Exception as error:
        st.error(f"Campaign failed: {error}")
        st.stop()


    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    if all_results:

        st.success(
            f"Successfully generated {len(all_results)} outreach emails!"
        )

        st.divider()

        st.header("📋 Generated B2B Leads")

        for index, result in enumerate(all_results, start=1):

            with st.expander(
                f"{index}. {result['Company']}",
                expanded=True
            ):

                st.markdown(
                    f"**Website:** {result['Website']}"
                )

                st.markdown(
                    f"**Business:** "
                    f"{result['Business Description']}"
                )

                st.markdown(
                    f"**Potential Pain Point:** "
                    f"{result['Potential Pain Point']}"
                )

                st.markdown(
                    f"**Email Subject:** "
                    f"{result['Email Subject']}"
                )

                st.markdown("### Personalized Cold Email")

                st.text_area(
                    "Email",
                    value=result["Cold Email"],
                    height=180,
                    key=f"email_{index}"
                )

        # --------------------------------------------------
        # SOURCES
        # --------------------------------------------------

        if all_sources:

            st.divider()
            st.header("🔗 Research Sources")

            for source in all_sources:
                st.markdown(
                    f"- [{source['title']}]({source['url']})"
                )

        # --------------------------------------------------
        # CSV DOWNLOAD
        # --------------------------------------------------

        df = pd.DataFrame(all_results)

        csv_data = df.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="📥 Download Campaign as CSV",
            data=csv_data,
            file_name="autopitch_ai_campaign.csv",
            mime="text/csv",
            use_container_width=True
        )
