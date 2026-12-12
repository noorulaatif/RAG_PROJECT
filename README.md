# RAG ATS Resume Checker
**Live demo:** https://noor-ats-checker.streamlit.app

Upload a resume and paste a job description. You get an ATS-style score, the matched and
missing skills, the resume lines that support each job requirement, and optional AI feedback.

## Run it

Needs Python 3.10 to 3.13.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The first check downloads the embedding model (about 90 MB), so it needs internet once.

**AI feedback (optional).** Create a free key at https://console.groq.com, copy `.env.example`
to `.env` and put the key there (or paste it in the sidebar). Or install [Ollama](https://ollama.com),
run `ollama pull llama3.2`, and choose "Ollama" in the sidebar to stay fully offline.
Model names change over time; you can edit the name in the sidebar.

Try it with `samples/resume.txt` and `samples/job_description.txt` (the person is fictional).

## How the RAG works

```
Resume (PDF/DOCX/TXT) -> text -> section-aware chunks -> embeddings -> ChromaDB
Job description -> requirement sentences -> [RETRIEVE] closest resume chunks
Weak points     ->                          [RETRIEVE] matching ATS guidelines
Requirements + evidence + guidelines -> [AUGMENT] prompt -> [GENERATE] LLM feedback
```

| File | Job |
|---|---|
| `ats/parser.py` | Read files, detect sections, chunk |
| `ats/rag.py` | Embeddings (all-MiniLM-L6-v2) and ChromaDB search |
| `ats/skills.py` | Keyword and alias matching using `data/skills.txt` |
| `ats/scorer.py` | Requirement matching and scoring |
| `ats/llm.py` | Prompt building and LLM call |
| `knowledge_base/` | ATS guidelines that get retrieved |
| `app.py` | Streamlit interface |

## Scoring (100 points)

| Part | Points | Rule |
|---|---|---|
| Skill keywords | 40 | Share of the job's skills found in the resume |
| Requirement match | 35 | Cosine similarity of each requirement to its best resume chunk, adjusted by keywords |
| Sections and contact | 15 | Email, phone and standard sections |
| Formatting and impact | 10 | Length, bullets, numbers, action verbs |

If the job description names no known skill, that part is left out and the rest is rescaled.

The LLM never sets the score, so the same input always gives the same score.

## Likely viva questions

- **Why RAG?** The LLM gets only the retrieved resume evidence and guidelines, which keeps its
  advice tied to the actual resume and reduces made-up claims.
- **Why keywords and embeddings?** Keywords catch exact terms such as "Docker". Embeddings catch
  similar meaning, such as "built web services" and "developed APIs".
- **Why section-aware chunks?** A chunk never mixes, say, education with projects, so the evidence
  shown is meaningful.

## Limitations

- The score is an estimate. Real ATS products differ and do not publish their rules.
- Skills are matched from `data/skills.txt`. Add the ones for your domain.
- The similarity thresholds were chosen by hand, not trained on labelled data.
- Scanned (image) PDFs are not read, and two-column layouts may extract in the wrong order.
- English only.

## Tests

```bash
pytest -q
```
