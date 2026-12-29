# AI Resume Analyzer 📝

A small Streamlit app that compares a resume with a job description and gives practical, role-specific feedback.

![Example showing how to review a backend role](.github/demo.svg)

Try a selectable-text PDF containing “Built a Python API with SQL” and a role asking for Python, SQL and Docker. Review whether the feedback separates missing evidence from missing experience. Only include skills you can demonstrate. Use fictional data when testing external feedback.

[Project banner](.github/banner.png) · [Portfolio](https://harshpreeetsingh.github.io/Fieldwork/portfolio.html)

## What it does

- Extracts selectable text from a PDF resume.
- Calculates a semantic match score using Sentence Transformers.
- Generates strengths, gaps, and suggestions with Groq.
- Lets you download the report and analyze another role.

## Run locally (tested with Python 3.12)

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

Upload a text-based PDF smaller than 10 MB. Use up to 20 pages and 40,000 extracted characters. Scanned PDFs need OCR first. Confirm sharing before analysis. The extracted text and job description are sent to Groq. Reports stay in the current Streamlit session until reset. Use synthetic data for testing. Scores are comparison signals, not hiring predictions.

## Security

`.env` is intentionally ignored and must never be committed. If an API key has ever been committed, revoke it in the provider dashboard and create a replacement; deleting the file alone does not remove it from Git history.

## Stack

Streamlit · pdfminer.six · Sentence Transformers · scikit-learn · Groq

## Community

[Join the Discord](https://discord.gg/yzRuSd8bgT) for setup help, troubleshooting and ideas. Mention **Resume-Analyzer** in **#app-support**. Use GitHub Issues for reproducible bugs and report security concerns privately.
