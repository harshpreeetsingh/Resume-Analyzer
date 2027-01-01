import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from streamlit.testing.v1 import AppTest

from test_analyzer import FIXTURES, build_pdf

REPORT = (
    '{"criteria":['
    '{"name":"Python","score":4,"assessment":"match","explanation":"API work is listed."},'
    '{"name":"Docker","score":1,"assessment":"gap","explanation":"No Docker evidence."}'
    '],"suggestions":["Add Docker only if you have used it."]}'
)


def _mock_client(content=REPORT, error=None):
    client = Mock()
    if error is not None:
        client.chat.completions.create.side_effect = error
    else:
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )
    return client


def _mock_model():
    model = Mock()
    model.encode.side_effect = lambda chunks: np.ones((len(chunks), 4))
    return model


def test_upload_and_analyze_redacts_pii_and_reuses_session():
    pdf = build_pdf(["Built a Python API with SQL. Contact ada@example.com"])
    client = _mock_client()
    with patch.dict(os.environ, {"GROQ_API_KEY": "test-only"}), patch(
        "groq.Groq", return_value=client
    ), patch("sentence_transformers.SentenceTransformer", return_value=_mock_model()):
        app = AppTest.from_file("main.py", default_timeout=90).run()
        app.file_uploader[0].upload("resume.pdf", pdf, "application/pdf")
        app.text_area[0].set_value("Need Python, SQL, and Docker")
        app.checkbox[0].check()
        app.button[0].click().run()
        assert not app.exception
        assert not app.error
        assert "Python" in app.text[-1].value
        user_content = client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
        assert "ada@example.com" not in user_content
        assert "[email]" in user_content
        app.run()
        assert client.chat.completions.create.call_count == 1


def test_missing_inputs_are_reported_before_api_key():
    with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False), patch("groq.Groq") as provider:
        app = AppTest.from_file("main.py", default_timeout=90).run()
        app.checkbox[0].check()
        app.button[0].click().run()
        assert "Upload both" in app.warning[0].value
        provider.assert_not_called()


def test_invalid_pdf_is_reported_before_api_key():
    with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False), patch("groq.Groq") as provider:
        app = AppTest.from_file("main.py", default_timeout=90).run()
        app.file_uploader[0].upload("resume.pdf", b"<html>not a pdf</html>", "application/pdf")
        app.text_area[0].set_value("Need Python")
        app.checkbox[0].check()
        app.button[0].click().run()
        assert "not a PDF" in app.error[0].value
        provider.assert_not_called()


def test_password_protected_pdf_shows_specific_error():
    pdf = (FIXTURES / "password.pdf").read_bytes()
    with patch.dict(os.environ, {"GROQ_API_KEY": "test-only"}), patch("groq.Groq") as provider:
        app = AppTest.from_file("main.py", default_timeout=90).run()
        app.file_uploader[0].upload("resume.pdf", pdf, "application/pdf")
        app.text_area[0].set_value("Need Python")
        app.checkbox[0].check()
        app.button[0].click().run()
        assert not app.exception
        assert "password-protected" in app.error[0].value
        provider.assert_not_called()


def test_failed_analysis_does_not_retry_until_requested():
    pdf = build_pdf(["Built a Python API with SQL"])
    client = _mock_client(error=RuntimeError("provider down"))
    with patch.dict(os.environ, {"GROQ_API_KEY": "test-only"}), patch(
        "groq.Groq", return_value=client
    ), patch("sentence_transformers.SentenceTransformer", return_value=_mock_model()):
        app = AppTest.from_file("main.py", default_timeout=90).run()
        app.file_uploader[0].upload("resume.pdf", pdf, "application/pdf")
        app.text_area[0].set_value("Need Python")
        app.checkbox[0].check()
        app.button[0].click().run()
        assert not app.exception
        assert "Analysis unavailable" in app.error[0].value
        assert client.chat.completions.create.call_count == 1
        app.run()
        assert client.chat.completions.create.call_count == 1
        next(b for b in app.button if b.label == "Retry analysis").click().run()
        assert client.chat.completions.create.call_count == 2
