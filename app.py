"""Start the web page: python app.py, then open http://localhost:7860

Needs the pro reference in output/reference/ (scripts/build_reference.py). The coaching note
needs DEEPSEEK_API_KEY, in the environment or in a file named .env (see .env.example); without
it the page shows the rule-based sentence.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

from tennis_contact.webapp import CSS, THEME, PublicLimits, build_app, models

if __name__ == "__main__":
    load_dotenv(Path(__file__).with_name(".env"))
    limits = None
    if "SPACE_ID" in os.environ:  # set by Hugging Face: this is the public page
        limits = PublicLimits()
        models()  # load them now, not while the first visitor waits
    build_app(Path("output/reference"), Path("output/example/example.pkl"), limits).launch(
        css=CSS, theme=THEME, max_file_size="1gb", footer_links=[]
    )
