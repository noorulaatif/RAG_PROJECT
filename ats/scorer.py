"""Step 3: transparent, repeatable scoring. The LLM never decides the score."""
import re

from .parser import BULLET_CHARS, chunk_resume, heading_of, split_sections
from .rag import VectorStore, knowledge_store
from .skills import find_skills

WEIGHTS = {"skills": 40, "relevance": 35, "sections": 15, "format": 10}

# Cosine similarity thresholds for all-MiniLM-L6-v2 (tune with your own examples).
MET, PARTIAL = 0.50, 0.32

ACTION_VERBS = {
    "achieved", "analyzed", "analysed", "automated", "built", "created", "delivered", "deployed",
    "designed", "developed", "engineered", "implemented", "improved", "increased", "integrated",
    "launched", "led", "managed", "migrated", "optimized", "optimised", "reduced", "tested", "trained",
}

_BOILERPLATE = re.compile(
    r"equal opportunity|benefits|we offer|perks|salary|ctc|about (us|the company)|location:|"
    r"apply (now|by|at)|job (title|type|id)", re.IGNORECASE)
_JD_HEADING = re.compile(
    r"^(requirements?|responsibilities|qualifications|what you.ll do|who you are|"
    r"nice to have|must have|skills( required)?|about the role|job description|the role)\s*:?$",
    re.IGNORECASE)


def jd_requirements(jd: str, limit: int = 30) -> list:
    """Split a job description into individual requirement sentences."""
    out, seen = [], set()
    for line in jd.split("\n"):
        line = line.strip().lstrip(BULLET_CHARS + " ")
        line = re.sub(r"^\d+[.)]\s*", "", line)
        for part in re.split(r"(?<=[.;])\s+(?=[A-Z])", line):
            part = part.strip(" ;.")
            short_but_useful = len(part.split()) < 4 and not find_skills(part)
            if (not part or short_but_useful or _JD_HEADING.match(part)
                    or _BOILERPLATE.search(part) or part.lower() in seen):
                continue
            seen.add(part.lower())
            out.append(part)
    return out[:limit]


def required_skills(text: str, have: set) -> set:
    """Skills a line asks for. In "FastAPI or Flask", having one of them is enough."""
    wanted = find_skills(text)
    for left, right in re.findall(r"([\w.+#/-]+),? or ([\w.+#/-]+)", text):
        a, b = find_skills(left), find_skills(right)
        if a & have:
            wanted -= b - have
        elif b & have:
            wanted -= a - have
    return wanted


def judge(similarity: float, wanted: set, have: set) -> tuple:
    """Combine meaning (similarity) with keywords. Returns (status, credit 0..1)."""
    credit = min(max((similarity - 0.20) / (0.55 - 0.20), 0.0), 1.0)
    if not wanted:  # no known skill named, so rely on meaning alone
        status = "Met" if similarity >= MET else "Partial" if similarity >= PARTIAL else "Missing"
        return status, credit
    found = wanted & have
    if found == wanted:
        return ("Met" if similarity >= PARTIAL else "Partial"), max(credit, 0.8)
    if found:
        return "Partial", min(max(credit, 0.4), 0.7)
    # None of the named skills appear: similar wording alone is not enough.
    return ("Partial" if similarity >= MET else "Missing"), min(credit, 0.4)


def match_requirements(requirements: list, store: VectorStore, resume_skills: set) -> list:
    results = []
    for req, hits in zip(requirements, store.search(requirements, k=2)):
        best = hits[0][1] if hits else 0.0
        wanted = required_skills(req, resume_skills)
        status, credit = judge(best, wanted, resume_skills)
        results.append({
            "requirement": req,
            "status": status,
            "similarity": round(best, 3),
            "credit": credit,
            "missing_skills": sorted(wanted - resume_skills),
            "evidence": [{"section": i["section"], "text": i["text"], "similarity": round(s, 3)}
                         for i, s in hits],
        })
    return results


def section_checks(text: str, sections: dict) -> list:
    """(label, passed, points, fix) - points add up to 15."""
    return [
        ("Email address", bool(re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text)), 2,
         "Add a professional email address at the top."),
        ("Phone number", bool(re.search(r"(\+?\d[\d\s().-]{8,}\d)", text)), 2,
         "Add a phone number at the top."),
        ("Summary / objective", "summary" in sections, 2,
         "Add a 2-3 line summary aimed at this role."),
        ("Skills section", "skills" in sections, 3, "Add a section titled 'Skills'."),
        ("Experience or projects", bool({"experience", "projects"} & sections.keys()), 4,
         "Add an 'Experience' or 'Projects' section."),
        ("Education", "education" in sections, 2, "Add an 'Education' section."),
    ]


def format_checks(text: str) -> list:
    """(label, passed, points, fix) - points add up to 10."""
    words = len(text.split())
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    bullets = sum(1 for l in lines if l[0] in BULLET_CHARS)
    numbers = len(re.findall(r"\d+(?:\.\d+)?\s*(?:%|\+|x\b|users|students|records|ms\b|hours|days)",
                             text, re.IGNORECASE))
    verbs = len(ACTION_VERBS & set(re.findall(r"[a-z]+", text.lower())))
    return [
        ("Reasonable length (200-1000 words)", 200 <= words <= 1000, 3,
         f"The resume has {words} words. Aim for 200-1000."),
        ("Uses bullet points", bullets >= 4, 2, "Describe work as short bullet points."),
        ("Measurable results", numbers >= 2, 3, "Quantify results (%, users, time saved)."),
        ("Action verbs", verbs >= 4, 2, "Start bullets with verbs such as Built, Designed, Improved."),
    ]


def _points(checks: list) -> int:
    return sum(p for _, ok, p, _ in checks if ok)


def analyze(resume_text: str, jd_text: str) -> dict:
    """Run the full pipeline and return everything the UI needs."""
    sections = split_sections(resume_text)
    chunks = chunk_resume(sections)
    requirements = jd_requirements(jd_text)
    if not chunks:
        raise ValueError("No text found in the resume. A scanned or image-only PDF cannot be read by an ATS.")
    if not requirements:
        raise ValueError("The job description is too short. Paste the full text.")

    resume_skills = find_skills(resume_text)
    jd_skills = set().union(*(required_skills(line, resume_skills) for line in jd_text.split("\n")))
    matched = sorted(jd_skills & resume_skills)
    missing = sorted(jd_skills - resume_skills)

    store = VectorStore(chunks)
    try:
        reqs = match_requirements(requirements, store, resume_skills)
    finally:
        store.close()

    sec, fmt = section_checks(resume_text, sections), format_checks(resume_text)
    breakdown = {
        "relevance": WEIGHTS["relevance"] * sum(r["credit"] for r in reqs) / len(reqs),
        "sections": _points(sec),
        "format": _points(fmt),
    }
    maximum = dict(WEIGHTS)
    if jd_skills:
        breakdown["skills"] = WEIGHTS["skills"] * len(matched) / len(jd_skills)
    else:
        maximum.pop("skills")  # nothing to compare, so score out of the rest
    score = round(100 * sum(breakdown.values()) / sum(maximum.values()))

    return {
        "score": score,
        "breakdown": {k: (round(breakdown[k], 1), maximum[k]) for k in maximum},
        "matched_skills": matched,
        "missing_skills": missing,
        "requirements": reqs,
        "checks": sec + fmt,
        "sections": sorted(sections),
        "guidance": retrieve_guidance(missing, reqs, sec + fmt),
    }


def retrieve_guidance(missing: list, reqs: list, checks: list, limit: int = 5) -> list:
    """Second retrieval: pull the advice that fits this resume's weak points."""
    queries = [fix for _, ok, _, fix in checks if not ok]
    if missing:
        queries.append("How to handle missing keywords and skills: " + ", ".join(missing))
    if any(r["status"] != "Met" for r in reqs):
        queries.append("How to tailor experience bullet points to job requirements")
    if not queries:
        queries = ["Final checks before submitting a resume to an ATS"]
    hits = knowledge_store().search(queries, k=2)
    picked = {}
    for rank in range(2):  # best hit for every query first, then second best
        for result in hits:
            if rank < len(result):
                item = result[rank][0]
                picked.setdefault(item["title"], item)
    return list(picked.values())[:limit]
