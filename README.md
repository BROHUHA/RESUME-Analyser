# BROHUHA — AI Resume Analyzer

A fast, offline-capable **AI Resume Analyzer** built with **FastAPI**, **spaCy**, and **SentenceTransformers (`all-MiniLM-L6-v2`)**.

## Features
- **Instant PDF Resume Parsing**: Extracts candidate contact info, page count, and technical skills using `pyresparser` + `pdfminer.six` + `spaCy`.
- **Local Semantic AI Engine (`all-MiniLM-L6-v2`)**:
  - **12-Role Semantic Career Fit**: Ranks top matching job roles using dense sentence embeddings and cosine similarity.
  - **Semantic ATS & Job Description Match**: Compares your resume against any pasted Job Description to compute ATS score and missing skills.
  - **Impact & Resume Health Audit**: Checks section completeness, strong action verbs, quantified metrics, and passive phrasing.
  - **Tailored Interview Prep**: Semantically retrieves relevant technical/behavioral interview questions with answer tips, plus a downloadable `.md` report.
- **Separate AI Performance Window**: Dedicated `/ai-performance` view showing model telemetry (embedding dimensions, parser latency, AI inference latency) and detailed score breakdowns.

## Project Structure
```text
├── App/
│   ├── App.py                 # Uvicorn server entrypoint
│   ├── web_server.py          # FastAPI backend & REST API
│   ├── local_ai.py            # Local SentenceTransformer semantic engine
│   ├── Courses.py             # Curated course recommendations
│   ├── requirements.txt       # Python dependencies
│   ├── Logo/                  # BROHUHA SVG logo & favicon
│   ├── static/                # Standard Web UI (HTML, CSS, JS)
│   │   ├── index.html
│   │   ├── app.js
│   │   ├── ai_performance.html
│   │   ├── ai_performance.js
│   │   └── styles.css
│   └── Uploaded_Resumes/      # Uploaded PDF storage
├── pyresparser/               # Patched ResumeParser for spaCy v3
├── LICENSE
└── README.md
```

## Setup & Run

```powershell
# 1. Create & activate virtual environment
python -m venv venvapp
.\venvapp\Scripts\Activate.ps1

# 2. Install dependencies & NLP models
pip install -r App\requirements.txt
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('stopwords')"

# 3. Copy patched resume_parser.py into site-packages
Copy-Item pyresparser\resume_parser.py venvapp\Lib\site-packages\pyresparser\resume_parser.py -Force

# 4. Run the web server
cd App
..\venvapp\Scripts\python.exe App.py
```

Open **http://127.0.0.1:8000/** in your browser.
