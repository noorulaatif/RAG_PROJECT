"""Step 1: turn a resume file into clean text, sections and chunks."""
import io
import re

from docx import Document
from pypdf import PdfReader

SECTION_HEADINGS = {
    "summary": ["summary", "professional summary", "profile", "objective", "career objective", "about me"],
    "skills": ["skills", "technical skills", "core skills", "key skills", "core competencies", "tech stack"],
    "experience": ["experience", "work experience", "professional experience", "employment history",
                   "work history", "internship", "internships"],
    "projects": ["projects", "academic projects", "personal projects", "key projects"],
    "education": ["education", "academic background", "academics", "qualifications"],
    "certifications": ["certifications", "certificates", "courses", "training"],
    "achievements": ["achievements", "awards", "accomplishments", "honors",
                     "extracurricular activities", "activities"],
}
_HEADING_LOOKUP = {alias: name for name, aliases in SECTION_HEADINGS.items() for alias in aliases}

BULLET_CHARS = "•●▪■‣◦∙*-–"


def extract_text(filename: str, data: bytes) -> str:
    """Read PDF, DOCX or TXT bytes and return plain text."""
    name = filename.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            reader.decrypt("")
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif name.endswith(".docx"):
        doc = Document(io.BytesIO(data))
        lines = []
        for p in doc.paragraphs:
            # Word list bullets are styling, not characters, so add one back.
            is_list = p.style is not None and p.style.name.startswith("List")
            lines.append(("• " if is_list else "") + p.text)
        for table in doc.tables:
            for row in table.rows:
                cells = []
                for cell in row.cells:
                    if cell.text not in cells:  # merged cells repeat
                        cells.append(cell.text)
                lines.append(" | ".join(cells))
        text = "\n".join(lines)
    elif name.endswith((".txt", ".md")):
        text = data.decode("utf-8", errors="ignore")
    else:
        raise ValueError("Unsupported file type. Upload a PDF, DOCX or TXT file.")
    return clean_text(text)


def clean_text(text: str) -> str:
    text = text.replace("\r", "\n").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    # PDFs often turn bullets into odd symbols (even invisible ones), so unify them.
    text = re.sub(r"(?m)^ ?[\x7f\uf000-\uf0ff•●○▪■‣◦∙·➢➤►✓✔❖◆] ?", "• ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def heading_of(line: str):
    key = re.sub(r"[^a-z ]", "", line.lower()).strip()
    return _HEADING_LOOKUP.get(key) if len(line) <= 40 else None


def split_sections(text: str) -> dict:
    """Group lines under the section heading they follow."""
    sections = {"header": []}
    current = "header"
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        found = heading_of(line)
        if found:
            current = found
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)
    return {k: v for k, v in sections.items() if v}


def chunk_resume(sections: dict, max_chars: int = 320) -> list:
    """Section-aware chunking: a chunk never crosses a section boundary."""
    chunks = []
    for section, lines in sections.items():
        buffer = ""
        for line in lines:
            starts_bullet = line[0] in BULLET_CHARS
            if buffer and (starts_bullet or len(buffer) + len(line) > max_chars):
                chunks.append({"section": section, "text": buffer})
                buffer = ""
            piece = line.lstrip(BULLET_CHARS + " ")
            buffer = f"{buffer} {piece}".strip()
        if buffer:
            chunks.append({"section": section, "text": buffer})
    return chunks
