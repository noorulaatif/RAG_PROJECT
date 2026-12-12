"""Streamlit UI for the RAG-based ATS resume checker. Run: streamlit run app.py"""
import streamlit as st
from dotenv import load_dotenv

from ats.llm import PROVIDERS, get_feedback
from ats.parser import extract_text
from ats.scorer import analyze

load_dotenv()
st.set_page_config(page_title="RAG ATS Checker", page_icon="📄", layout="wide")
st.title("📄 RAG ATS Resume Checker")
st.caption("Upload a resume, paste a job description, and see the match score with evidence.")

with st.sidebar:
    st.header("AI feedback (optional)")
    provider = st.selectbox("Provider", list(PROVIDERS))
    api_key = ""
    if PROVIDERS[provider]["key_env"]:
        api_key = st.text_input("API key", type="password",
                                help="Free key from console.groq.com. Leave empty if set in .env")
    model = st.text_input("Model", PROVIDERS[provider]["model"], key=f"model-{provider}")
    st.info("The score works without any key. With AI feedback on, resume and job text "
            "are sent to the provider you choose.")

left, right = st.columns(2)
with left:
    upload = st.file_uploader("Resume (PDF, DOCX or TXT)", type=["pdf", "docx", "txt"])
with right:
    jd = st.text_area("Job description", height=220, placeholder="Paste the full job description")

if st.button("Check my resume", type="primary"):
    for name in ("result", "feedback"):
        st.session_state.pop(name, None)
    if not upload or not jd.strip():
        st.warning("Add both a resume and a job description.")
    else:
        try:
            with st.spinner("Analysing (the first run downloads a ~90 MB model)..."):
                text = extract_text(upload.name, upload.getvalue())
                st.session_state.result = analyze(text, jd)
                st.session_state.resume_text = text
                st.session_state.jd = jd
        except Exception as e:
            st.error(f"Could not analyse: {e}")

result = st.session_state.get("result")
if result:
    score = result["score"]
    verdict = "Strong match" if score >= 75 else "Moderate match" if score >= 55 else "Weak match"
    st.divider()
    st.subheader(f"ATS score: {score}/100 — {verdict}")
    st.progress(score / 100)
    names = {"skills": "Skill keywords", "relevance": "Requirement match",
             "sections": "Sections & contact", "format": "Formatting & impact"}
    for col, (key, (got, out_of)) in zip(st.columns(len(result["breakdown"])), result["breakdown"].items()):
        col.metric(names[key], f"{got:g} / {out_of}")

    tab_skills, tab_reqs, tab_checks, tab_ai, tab_text = st.tabs(
        ["Skills", "Requirements & evidence", "Checks & tips", "AI feedback", "What the ATS reads"])

    with tab_skills:
        a, b = st.columns(2)
        a.markdown("**✅ Found in your resume**")
        a.write(", ".join(result["matched_skills"]) or "None")
        b.markdown("**❌ Missing from your resume**")
        b.write(", ".join(result["missing_skills"]) or "None")

    with tab_reqs:
        st.caption("For each job requirement, the closest parts of your resume are retrieved from the vector store.")
        icons = {"Met": "✅", "Partial": "🟡", "Missing": "❌"}
        for r in result["requirements"]:
            with st.expander(f"{icons[r['status']]} {r['status']} — {r['requirement']}"):
                if r["missing_skills"]:
                    st.write("Missing keywords: " + ", ".join(r["missing_skills"]))
                for e in r["evidence"]:
                    st.markdown(f"**{e['section'].title()}** (similarity {e['similarity']:.2f})")
                    st.text(e["text"])

    with tab_checks:
        for label, ok, _, fix in result["checks"]:
            st.write(f"✅ {label}" if ok else f"❌ {label}: {fix}")
        st.markdown("#### Advice retrieved for your resume")
        for g in result["guidance"]:
            st.markdown(f"**{g['title']}**")
            st.write(g["text"][len(g["title"]) + 2:])

    with tab_ai:
        if st.button("Generate AI feedback"):
            try:
                with st.spinner("Writing feedback..."):
                    st.session_state.feedback = get_feedback(
                        result, st.session_state.jd, provider, api_key, model)
            except Exception as e:
                st.error(f"AI feedback failed: {e}")
        if "feedback" in st.session_state:
            st.markdown(st.session_state.feedback)
            st.download_button("Download feedback", st.session_state.feedback, "ats_feedback.md")

    with tab_text:
        st.caption("If this looks jumbled or incomplete, a real ATS will probably struggle too.")
        st.text(st.session_state.resume_text)
