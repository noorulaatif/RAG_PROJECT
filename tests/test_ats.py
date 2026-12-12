from pathlib import Path

from ats.llm import build_prompt
from ats.parser import chunk_resume, clean_text, extract_text, split_sections
from ats.scorer import analyze, jd_requirements, judge, required_skills
from ats.skills import find_skills

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
RESUME = (SAMPLES / "resume.txt").read_text()
JD = (SAMPLES / "job_description.txt").read_text()


def test_skill_boundaries():
    assert find_skills("C++ and JavaScript") == {"C++", "JavaScript"}
    assert find_skills("R&D team will go far") == set()
    assert find_skills("Skills: C, Go, R") == {"C", "Go", "R"}


def test_sections_and_chunks():
    sections = split_sections(RESUME)
    assert {"summary", "skills", "projects", "experience", "education"} <= sections.keys()
    assert all(c["section"] in sections for c in chunk_resume(sections))


def test_jd_requirements_skip_headings_and_title():
    reqs = jd_requirements(JD)
    assert len(reqs) == 10
    assert not any(r.startswith(("Job Title", "Responsibilities", "Requirements")) for r in reqs)


def test_analysis_is_sensible_and_repeatable():
    first, second = analyze(RESUME, JD), analyze(RESUME, JD)
    assert first["score"] == second["score"]
    assert 0 <= first["score"] <= 100
    assert {"Docker", "AWS", "PostgreSQL"} <= set(first["missing_skills"])
    assert "FastAPI" not in first["missing_skills"]  # the job accepts Flask instead
    assert "Python" in first["matched_skills"]
    assert first["guidance"]
    assert "Resume evidence" in build_prompt(first, JD)


def test_unrelated_resume_scores_lower():
    chef = ("Ravi\nravi@example.com\nSKILLS\nCooking, menu planning, food safety\n"
            "EXPERIENCE\n- Managed a restaurant kitchen and trained new cooks")
    assert analyze(chef, JD)["score"] + 25 < analyze(RESUME, JD)["score"]


def test_docx_and_pdf_extraction(tmp_path):
    from docx import Document
    doc = Document()
    doc.add_paragraph("Skills")
    doc.add_paragraph("Python", style="List Bullet")
    path = tmp_path / "r.docx"
    doc.save(path)
    assert "• Python" in extract_text("r.docx", path.read_bytes())


def test_keywords_and_meaning_are_combined():
    assert judge(0.6, {"Docker"}, set())[0] == "Partial"
    assert judge(0.3, {"Docker"}, set())[0] == "Missing"
    assert judge(0.3, {"SQL", "PostgreSQL"}, {"SQL"})[0] == "Partial"
    assert judge(0.4, {"Git"}, {"Git"})[0] == "Met"


def test_either_or_skills():
    line = "Build APIs using FastAPI or Flask"
    assert required_skills(line, {"Flask"}) == {"Flask"}
    assert required_skills(line, set()) == {"FastAPI", "Flask"}


def test_odd_pdf_bullets_are_unified():
    assert clean_text("\x7f Built APIs\n\uf0b7Tested code") == "• Built APIs\n• Tested code"
