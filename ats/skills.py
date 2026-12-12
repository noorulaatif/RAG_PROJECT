"""Keyword layer: find known skills in text, including common aliases."""
import re
from pathlib import Path

SKILLS_FILE = Path(__file__).resolve().parent.parent / "data" / "skills.txt"


def load_skills(path: Path = SKILLS_FILE) -> dict:
    """Each line: Canonical name | alias | alias ..."""
    skills = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        names = [n.strip() for n in line.split("|") if n.strip()]
        skills[names[0].lstrip("=")] = names
    return skills


def _pattern(alias: str):
    # "=R" means: match this alias case-sensitively (short words such as R or Go).
    flags = re.IGNORECASE
    if alias.startswith("="):
        alias, flags = alias[1:], 0
    body = re.escape(alias).replace(r"\ ", r"[\s\-]+")
    # Custom boundaries so that C does not match C++ and Java does not match JavaScript.
    return re.compile(rf"(?<![A-Za-z0-9+#&]){body}(?![A-Za-z0-9+#&])", flags)


_COMPILED = {name: [_pattern(a) for a in aliases] for name, aliases in load_skills().items()}


def find_skills(text: str) -> set:
    return {name for name, patterns in _COMPILED.items() if any(p.search(text) for p in patterns)}
