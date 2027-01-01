# Resume Analyzer

Streamlit app that compares a text-based PDF resume with one job description. It reports a local similarity score, a term overlap list, and a Groq-generated review of matches and gaps.

![Example showing how to review a backend role](.github/demo.svg)

The walkthrough uses fictional data: a CV with “Built a Python API with SQL” and a role that asks for Python, SQL, and Docker. Check every suggestion against work you can actually demonstrate.

[Project banner](.github/banner.png) · [Portfolio](https://harshpreeetsingh.github.io/Fieldwork/portfolio.html)

## What it does

- Validates the upload as a PDF, then extracts selectable text.
- Scores resume/job-description similarity with `all-mpnet-base-v2`. Long documents are split into overlapping chunks before the vectors are averaged.
- Lists job-description terms that do or do not appear in the extracted resume text.
- Asks Groq for a JSON report of criterion scores, gaps, and edit suggestions.
- Keeps the result in the current Streamlit session so a rerun does not call the model again.

The similarity score is a comparison signal. It is not an ATS result and not a hiring prediction.

## Why this exists

A resume is usually reviewed against one role, not in the abstract. This app keeps that comparison local where it can: PDF checks, text extraction, embeddings, and term overlap all run on the machine that starts Streamlit. The written review is the only step that leaves the machine, and only after consent.

## Run locally

Tested with Python 3.12.

```bash
git clone https://github.com/harshpreeetsingh/Resume-Analyzer.git
cd Resume-Analyzer
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set `GROQ_API_KEY`. Then:

```bash
streamlit run main.py
```

Upload a text-based PDF smaller than 10 MB, up to 20 pages and 40,000 extracted characters. The app checks the PDF and extracted text before it asks for `GROQ_API_KEY`. Scanned PDFs need OCR first. Password-protected files must be exported unlocked.

```bash
pip install -r requirements-dev.txt
ruff check .
python test_privacy.py
pytest -q
```

The tests mock Groq and do not need a paid API key.

## Design decisions

- PDF parsing uses pdfminer.six and checks the `%PDF-` header in the first 1,024 bytes, page count, encryption, and extracted length. Page count comes from the PDF page tree, not form-feed characters.
- Contact details are redacted before the Groq request: emails, phone numbers, and URLs. The local similarity score still uses the extracted resume text.
- Resume and job-description text are sent as JSON fields. The system prompt tells the model to treat those fields as data.
- The report is rendered with `st.text`, so model output is not interpreted as HTML or Markdown.
- `all-mpnet-base-v2` truncates long inputs, so the matcher encodes overlapping chunks and mean-pools the embeddings.
- A failed Groq or model call is stored as an error. The app waits for Retry instead of repeating the request on every rerun.

## Limitations

- Image-only PDFs produce no text.
- Term overlap is a literal check. It misses synonyms and can flag ordinary words from the job description.
- Chunked cosine similarity is still a coarse match. It does not know which skills are required versus preferred.
- Groq receives redacted resume text and the job description. Do not paste confidential employer material.
- Reports stay in Streamlit session state until you reset the form. They are not written to disk by this app.
- The first similarity run downloads the embedding model.

## Security

`.env` is ignored and must not be committed. If an API key has ever been committed, revoke it in the provider dashboard and create a replacement. Deleting the file does not remove the key from Git history.

## Stack

Streamlit · pdfminer.six · Sentence Transformers · scikit-learn · Groq

## Attribution

The first version of this app followed the public Altoks AI resume-analyzer tutorial. Later changes added PDF validation, consent, session reuse, redaction, tests, and the matching and report flow in this repository.

## License

Apache License 2.0. See [LICENSE](LICENSE).

## Community

[Join the Discord](https://discord.gg/yzRuSd8bgT) for setup help, troubleshooting and ideas. Mention **Resume-Analyzer** in **#app-support**. Use GitHub Issues for reproducible bugs and report security concerns privately.
