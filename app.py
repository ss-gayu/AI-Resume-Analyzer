"""
app.py
AI Resume Analyzer & ATS Score Checker

A Streamlit web application that allows users to upload a resume (PDF)
and a job description, then generates an ATS-style evaluation report
including match score, skills comparison, strength analysis, and
interview preparation questions.

Run with:
    streamlit run app.py
"""

import os
from typing import List

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from dotenv import load_dotenv

from utils.pdf_parser import extract_text_from_pdf, clean_text, PDFParseError
from utils.skill_extractor import extract_skills, find_missing_skills, COMMON_SKILLS
from utils.ats_calculator import (
    calculate_ats_score,
    get_score_category,
    generate_strength_analysis,
)
from utils.interview_generator import generate_interview_questions


# ----------------------------------------------------------------------
# App Configuration
# ----------------------------------------------------------------------
load_dotenv()

st.set_page_config(
    page_title="AI Resume Analyzer & ATS Score Checker",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------
# Custom Styling
# ----------------------------------------------------------------------
CUSTOM_CSS = """
<style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        color: #1f4e79;
        padding-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #5a6b7b;
        padding-bottom: 1.2rem;
    }
    .section-title {
        font-size: 1.4rem;
        font-weight: 600;
        color: #1f4e79;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
        border-bottom: 2px solid #e6e9ed;
        padding-bottom: 0.3rem;
    }
    .metric-card {
        background-color: #f7f9fb;
        border-radius: 10px;
        padding: 1rem;
        border: 1px solid #e6e9ed;
    }
    .skill-pill-found {
        display: inline-block;
        background-color: #e6f4ea;
        color: #1e7e34;
        border-radius: 16px;
        padding: 4px 12px;
        margin: 3px;
        font-size: 0.85rem;
        font-weight: 500;
    }
    .skill-pill-missing {
        display: inline-block;
        background-color: #fdeaea;
        color: #c0392b;
        border-radius: 16px;
        padding: 4px 12px;
        margin: 3px;
        font-size: 0.85rem;
        font-weight: 500;
    }
    .skill-pill-jd {
        display: inline-block;
        background-color: #eaf1fb;
        color: #2c5fa8;
        border-radius: 16px;
        padding: 4px 12px;
        margin: 3px;
        font-size: 0.85rem;
        font-weight: 500;
    }
    .stButton>button {
        background-color: #1f4e79;
        color: white;
        font-weight: 600;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
    }
    .stButton>button:hover {
        background-color: #163a5c;
        color: white;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Helper Rendering Functions
# ----------------------------------------------------------------------
def render_skill_pills(skills: List[str], style: str) -> str:
    """
    Build an HTML string of styled skill "pill" badges.

    Args:
        skills (List[str]): List of skill names to render.
        style (str): One of 'found', 'missing', or 'jd' to determine
            the pill's CSS class/color scheme.

    Returns:
        str: HTML markup containing the skill pills, or a fallback
            message if the list is empty.
    """
    css_class_map = {
        "found": "skill-pill-found",
        "missing": "skill-pill-missing",
        "jd": "skill-pill-jd",
    }
    css_class = css_class_map.get(style, "skill-pill-found")

    if not skills:
        return "<i>None detected</i>"

    pills = "".join(f'<span class="{css_class}">{skill}</span>' for skill in skills)
    return pills


def render_gauge_chart(score: float) -> go.Figure:
    """
    Create a Plotly gauge chart visualizing the ATS match score.

    Args:
        score (float): ATS score percentage (0-100).

    Returns:
        go.Figure: A configured Plotly gauge chart figure.
    """
    _, color = get_score_category(score)

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "%", "font": {"size": 40}},
            title={"text": "ATS Match Score", "font": {"size": 20}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 30], "color": "#fdecea"},
                    {"range": [30, 50], "color": "#fdf3e3"},
                    {"range": [50, 75], "color": "#fdf9e3"},
                    {"range": [75, 100], "color": "#e8f8f0"},
                ],
                "threshold": {
                    "line": {"color": "#1f4e79", "width": 4},
                    "thickness": 0.8,
                    "value": score,
                },
            },
        )
    )
    fig.update_layout(height=320, margin={"l": 30, "r": 30, "t": 60, "b": 10})
    return fig


def render_skills_bar_chart(
    resume_skills: List[str], jd_skills: List[str], all_relevant_skills: List[str]
) -> go.Figure:
    """
    Create a Plotly grouped bar chart comparing skill presence in the
    resume versus the job description.

    Args:
        resume_skills (List[str]): Skills found in the resume.
        jd_skills (List[str]): Skills found in the job description.
        all_relevant_skills (List[str]): Union of skills to display
            on the chart's x-axis.

    Returns:
        go.Figure: A configured Plotly grouped bar chart figure.
    """
    resume_set = set(resume_skills)
    jd_set = set(jd_skills)

    resume_values = [1 if s in resume_set else 0 for s in all_relevant_skills]
    jd_values = [1 if s in jd_set else 0 for s in all_relevant_skills]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=all_relevant_skills,
            y=resume_values,
            name="In Resume",
            marker_color="#1f4e79",
        )
    )
    fig.add_trace(
        go.Bar(
            x=all_relevant_skills,
            y=jd_values,
            name="In Job Description",
            marker_color="#2ecc71",
        )
    )
    fig.update_layout(
        barmode="group",
        height=400,
        yaxis=dict(tickvals=[0, 1], ticktext=["No", "Yes"], range=[0, 1.2]),
        xaxis_title="Skill",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin={"l": 30, "r": 30, "t": 40, "b": 100},
    )
    fig.update_xaxes(tickangle=-45)
    return fig


# ----------------------------------------------------------------------
# Session State Initialization
# ----------------------------------------------------------------------
if "analysis_done" not in st.session_state:
    st.session_state.analysis_done = False
if "results" not in st.session_state:
    st.session_state.results = {}


# ----------------------------------------------------------------------
# Sidebar Navigation
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 📄 AI Resume Analyzer")
    st.markdown("**ATS Score Checker**")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        options=["🏠 Home & Upload", "📊 Dashboard", "🧠 Resume Insights", "🎤 Interview Prep", "ℹ️ About"],
        index=0,
    )

    st.markdown("---")
    use_openai = st.checkbox(
        "Use OpenAI for interview questions (optional)",
        value=False,
        help="Requires OPENAI_API_KEY set in your .env file. Falls back to "
        "built-in question templates if unavailable.",
    )

    st.markdown("---")
    st.caption("Built with Streamlit, PyPDF2, scikit-learn & Plotly")


# ----------------------------------------------------------------------
# Page: Home & Upload
# ----------------------------------------------------------------------
if page == "🏠 Home & Upload":
    st.markdown('<div class="main-header">AI Resume Analyzer & ATS Score Checker</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Upload your resume (PDF) and paste a job description to '
        "get an instant ATS-style evaluation, skills comparison, and interview prep.</div>",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-title">1. Upload Resume (PDF)</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Upload your resume", type=["pdf"], label_visibility="collapsed")

    with col2:
        st.markdown('<div class="section-title">2. Paste Job Description</div>', unsafe_allow_html=True)
        job_description = st.text_area(
            "Job description",
            height=220,
            placeholder="Paste the full job description here...",
            label_visibility="collapsed",
        )

    st.markdown("")
    analyze_clicked = st.button("🔍 Analyze Resume", type="primary", use_container_width=False)

    if analyze_clicked:
        # ---- Validation ----
        errors = []

        if uploaded_file is None:
            errors.append("Please upload a resume in PDF format.")

        if not job_description or not job_description.strip():
            errors.append("Please paste a job description before analyzing.")

        resume_text = ""
        if uploaded_file is not None:
            try:
                file_bytes = uploaded_file.read()
                resume_text = extract_text_from_pdf(file_bytes)
                resume_text = clean_text(resume_text)
            except PDFParseError as e:
                errors.append(str(e))
            except Exception:
                errors.append(
                    "An unexpected error occurred while reading the PDF. "
                    "Please try a different file."
                )

        if errors:
            for err in errors:
                st.error(err)
        else:
            with st.spinner("Analyzing your resume against the job description..."):
                try:
                    ats_score = calculate_ats_score(resume_text, job_description)
                    resume_skills = extract_skills(resume_text, COMMON_SKILLS)
                    jd_skills = extract_skills(job_description, COMMON_SKILLS)
                    missing_skills = find_missing_skills(resume_skills, jd_skills)
                    analysis = generate_strength_analysis(
                        resume_skills, jd_skills, missing_skills, ats_score
                    )
                    interview_qs = generate_interview_questions(
                        job_description, jd_skills, use_openai=use_openai
                    )

                    st.session_state.results = {
                        "ats_score": ats_score,
                        "resume_skills": resume_skills,
                        "jd_skills": jd_skills,
                        "missing_skills": missing_skills,
                        "analysis": analysis,
                        "interview_qs": interview_qs,
                        "resume_text": resume_text,
                        "job_description": job_description,
                    }
                    st.session_state.analysis_done = True

                    st.success("Analysis complete! Head to the **Dashboard** tab to view your results.")
                except Exception as exc:
                    st.error(
                        "Something went wrong during analysis. Please check your inputs "
                        f"and try again. (Details: {exc})"
                    )

    if not st.session_state.analysis_done:
        st.info("Upload a resume and paste a job description, then click **Analyze Resume** to begin.")


# ----------------------------------------------------------------------
# Page: Dashboard
# ----------------------------------------------------------------------
elif page == "📊 Dashboard":
    st.markdown('<div class="main-header">📊 Dashboard</div>', unsafe_allow_html=True)

    if not st.session_state.analysis_done:
        st.warning("No analysis found. Please go to **Home & Upload** and run an analysis first.")
    else:
        results = st.session_state.results
        ats_score = results["ats_score"]
        resume_skills = results["resume_skills"]
        jd_skills = results["jd_skills"]
        missing_skills = results["missing_skills"]
        category, _ = get_score_category(ats_score)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("ATS Score", f"{ats_score}%", category)
        with col2:
            st.metric("Skills Matched", f"{len(set(resume_skills) & set(jd_skills))} / {len(jd_skills) if jd_skills else 0}")
        with col3:
            st.metric("Missing Skills", f"{len(missing_skills)}")

        st.markdown("---")

        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(render_gauge_chart(ats_score), use_container_width=True)
        with col_b:
            all_relevant = sorted(set(resume_skills) | set(jd_skills))
            if all_relevant:
                st.plotly_chart(
                    render_skills_bar_chart(resume_skills, jd_skills, all_relevant),
                    use_container_width=True,
                )
            else:
                st.info("No recognized technical skills were found in either document.")

        st.markdown("---")
        st.markdown('<div class="section-title">Skills Found in Resume</div>', unsafe_allow_html=True)
        st.markdown(render_skill_pills(resume_skills, "found"), unsafe_allow_html=True)

        st.markdown('<div class="section-title">Skills Found in Job Description</div>', unsafe_allow_html=True)
        st.markdown(render_skill_pills(jd_skills, "jd"), unsafe_allow_html=True)

        st.markdown('<div class="section-title">Missing Skills (in JD, not in Resume)</div>', unsafe_allow_html=True)
        st.markdown(render_skill_pills(missing_skills, "missing"), unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Page: Resume Insights
# ----------------------------------------------------------------------
elif page == "🧠 Resume Insights":
    st.markdown('<div class="main-header">🧠 Resume Insights</div>', unsafe_allow_html=True)

    if not st.session_state.analysis_done:
        st.warning("No analysis found. Please go to **Home & Upload** and run an analysis first.")
    else:
        analysis = st.session_state.results["analysis"]

        col1, col2 = st.columns(2)

        with col1:
            st.markdown('<div class="section-title">✅ Strengths</div>', unsafe_allow_html=True)
            for item in analysis["strengths"]:
                st.markdown(f"- {item}")

            st.markdown('<div class="section-title">⚠️ Weaknesses</div>', unsafe_allow_html=True)
            for item in analysis["weaknesses"]:
                st.markdown(f"- {item}")

        with col2:
            st.markdown('<div class="section-title">🔑 Missing Keywords</div>', unsafe_allow_html=True)
            if analysis["missing_keywords"]:
                for item in analysis["missing_keywords"]:
                    st.markdown(f"- {item}")
            else:
                st.markdown("- No missing keywords detected. Great job!")

            st.markdown('<div class="section-title">💡 Improvement Suggestions</div>', unsafe_allow_html=True)
            for item in analysis["suggestions"]:
                st.markdown(f"- {item}")


# ----------------------------------------------------------------------
# Page: Interview Prep
# ----------------------------------------------------------------------
elif page == "🎤 Interview Prep":
    st.markdown('<div class="main-header">🎤 Interview Preparation</div>', unsafe_allow_html=True)

    if not st.session_state.analysis_done:
        st.warning("No analysis found. Please go to **Home & Upload** and run an analysis first.")
    else:
        interview_qs = st.session_state.results["interview_qs"]

        st.markdown('<div class="section-title">💻 Technical Interview Questions</div>', unsafe_allow_html=True)
        for i, q in enumerate(interview_qs["technical"], start=1):
            st.markdown(f"**{i}.** {q}")

        st.markdown('<div class="section-title">🤝 HR Interview Questions</div>', unsafe_allow_html=True)
        for i, q in enumerate(interview_qs["hr"], start=1):
            st.markdown(f"**{i}.** {q}")


# ----------------------------------------------------------------------
# Page: About
# ----------------------------------------------------------------------
elif page == "ℹ️ About":
    st.markdown('<div class="main-header">ℹ️ About This App</div>', unsafe_allow_html=True)
    st.markdown(
        """
        **AI Resume Analyzer & ATS Score Checker** helps job seekers understand
        how well their resume aligns with a target job description using
        techniques inspired by real Applicant Tracking Systems (ATS).

        **How it works:**
        1. Upload your resume as a PDF file.
        2. Paste the job description you're targeting.
        3. The app extracts text, computes a TF-IDF + cosine similarity
           based ATS score, compares technical skills, and generates
           a strengths/weaknesses report.
        4. Get tailored technical and HR interview questions to help you prepare.

        **Disclaimer:** This tool provides automated, heuristic-based feedback
        and is intended for guidance purposes only. It does not guarantee
        outcomes with any real-world ATS or hiring process.
        """
    )
