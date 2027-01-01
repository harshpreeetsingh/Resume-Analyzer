import os
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


def run_privacy_checks():
    with patch.dict(os.environ, {"GROQ_API_KEY": "test-only"}), patch("groq.Groq") as provider:
        app = AppTest.from_file("main.py", default_timeout=90).run()
        assert not app.exception
        app.button[0].click().run()
        assert "Confirm sharing" in app.warning[0].value
        app.checkbox[0].check()
        app.button[0].click().run()
        assert "Upload both" in app.warning[0].value, app.warning[0].value
        provider.assert_not_called()
        app.session_state.form_submitted = True
        app.session_state.analysis = (0.8, "Synthetic report")
        app.run()
        assert not app.exception
        provider.assert_not_called()
        next(b for b in app.button if b.label == "Analyze another role").click().run()
        assert not app.exception and "analysis" not in app.session_state
        assert not app.session_state.resume and not app.session_state.job_desc


def test_privacy_flow():
    run_privacy_checks()


if __name__ == "__main__":
    run_privacy_checks()
