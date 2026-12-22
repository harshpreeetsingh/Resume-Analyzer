# AI Resume Analyzer 📝

A small Streamlit app that compares a resume with a job description and gives practical, role-specific feedback.

## What it does

- Extracts selectable text from a PDF resume.
- Calculates a semantic match score using Sentence Transformers.
- Generates strengths, gaps, and suggestions with Groq.
- Lets you download the report and analyze another role.

## Run locally

```bash
git clone https://github.com/harshpreeetsingh/Resume-Analyzer.git
cd Resume-Analyzer
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

Create `.env` with `GROQ_API_KEY=your_key_here`, then run:

```bash
streamlit run main.py
```

Upload a text-based PDF smaller than 10 MB. Scanned PDFs need OCR first. Scores are comparison signals, not hiring predictions.

## Security

`.env` is intentionally ignored and must never be committed. If an API key has ever been committed, revoke it in the provider dashboard and create a replacement; deleting the file alone does not remove it from Git history.

## Stack

Streamlit · pdfminer.six · Sentence Transformers · scikit-learn · Groq
