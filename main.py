import os

import streamlit as st
from dotenv import load_dotenv

from analyzer import (
    EMBEDDING_MODEL,
    MAX_JOB_CHARS,
    PdfError,
    average_score_ratio,
    calculate_similarity,
    extract_resume_text,
    format_report,
    get_report,
    keyword_overlap,
    parse_report,
    read_upload_bytes,
)

load_dotenv()

if "form_submitted" not in st.session_state:
    st.session_state.form_submitted = False
if "resume" not in st.session_state:
    st.session_state.resume = ""
if "job_desc" not in st.session_state:
    st.session_state.job_desc = ""

st.set_page_config(page_title="Resume Analyzer")
st.title("Resume Analyzer")
st.caption("Compare a resume with one job description and review the gaps before you apply.")


@st.cache_resource(show_spinner="Loading the matching model…")
def get_ats_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


def reset_session():
    st.session_state.form_submitted = False
    st.session_state.resume = ""
    st.session_state.job_desc = ""
    st.session_state.pop("analysis", None)
    st.session_state.pop("analysis_error", None)


def current_api_key() -> str | None:
    key = os.getenv("GROQ_API_KEY")
    return key.strip() if key and key.strip() else None


if not st.session_state.form_submitted:
    with st.form("my_form"):
        resume_file = st.file_uploader(
            "Upload your Resume/CV in PDF format (max 10 MB)",
            type="pdf",
        )
        st.session_state.job_desc = st.text_area(
            "Enter the Job Description of the role you are applying for:",
            placeholder="Job Description...",
            max_chars=MAX_JOB_CHARS,
        )
        consent = st.checkbox(
            "Send a redacted copy of the resume text and job description to Groq for this report."
        )
        submitted = st.form_submit_button("Analyze")
        if submitted:
            if not consent:
                st.warning("Confirm sharing with Groq to continue.")
                st.stop()
            if st.session_state.job_desc.strip() and resume_file:
                try:
                    pdf_bytes = read_upload_bytes(resume_file)
                    st.session_state.resume = extract_resume_text(pdf_bytes)
                except PdfError as exc:
                    st.error(str(exc))
                    st.stop()
                if not current_api_key():
                    st.error("Configure GROQ_API_KEY before analyzing.")
                    st.stop()
                st.session_state.job_desc = st.session_state.job_desc.strip()
                st.session_state.form_submitted = True
                st.session_state.pop("analysis", None)
                st.session_state.pop("analysis_error", None)
                st.rerun()
            else:
                st.warning("Please Upload both Resume and Job Description to analyze")


if st.session_state.form_submitted:
    if st.session_state.get("analysis_error"):
        st.error(st.session_state.analysis_error)
        retry, back = st.columns(2)
        if retry.button("Retry analysis"):
            st.session_state.pop("analysis_error", None)
            st.rerun()
        if back.button("Return to upload"):
            reset_session()
            st.rerun()
        st.stop()

    score_place = st.empty()
    score_place.info("Generating your analysis…")

    try:
        if "analysis" not in st.session_state:
            ats_score = calculate_similarity(
                get_ats_model(),
                st.session_state.resume,
                st.session_state.job_desc,
            )
            raw_report = get_report(
                st.session_state.resume,
                st.session_state.job_desc,
                current_api_key(),
            )
            parsed = parse_report(raw_report)
            report = format_report(parsed)
            overlap = keyword_overlap(st.session_state.resume, st.session_state.job_desc)
            st.session_state.analysis = {
                "score": ats_score,
                "report": report,
                "parsed": parsed,
                "overlap": overlap,
            }
        analysis = st.session_state.analysis
    except Exception:
        st.session_state.analysis_error = (
            "Analysis unavailable. Check the model connection and API configuration."
        )
        score_place.empty()
        st.rerun()
        st.stop()

    if isinstance(analysis, tuple):
        ats_score, report = analysis
        parsed = parse_report(report)
        overlap = keyword_overlap(st.session_state.resume, st.session_state.job_desc)
    else:
        ats_score = analysis["score"]
        report = analysis["report"]
        parsed = analysis["parsed"]
        overlap = analysis["overlap"]
    avg_score = average_score_ratio(parsed, report)

    col1, col2 = st.columns(2, border=True)
    with col1:
        st.write("Resume and job description similarity")
        st.subheader(f"{ats_score:.0%}")
    with col2:
        st.write("Average score from the report criteria")
        st.subheader(f"{avg_score:.0%}" if avg_score is not None else "Not available")
    score_place.success("Analysis ready")

    with st.expander("Extracted resume text"):
        st.text(st.session_state.resume)

    st.subheader("Job description terms")
    present = ", ".join(overlap["present"]) or "None found"
    missing = ", ".join(overlap["missing"]) or "None found"
    st.write(f"Present in the resume: {present}")
    st.write(f"Not found in the resume: {missing}")

    st.subheader("Analysis report")
    st.text(report)

    st.download_button(
        label="Download Report",
        data=report,
        file_name="report.txt",
        icon=":material/download:",
    )
    if st.button("Analyze another role"):
        reset_session()
        st.rerun()
