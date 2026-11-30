# BROHUHA AI Resume Analyzer — Full Technical Summary & Reference

A complete guide to the architecture, AI/ML concepts, terms, files, and functions used in **BROHUHA AI Resume Analyzer** (3rd-year BCA AI/ML Project).

---

## 1. System Architecture Overview

The application is an **offline-capable, multi-modal AI web application** built with **FastAPI** (backend), **HTML/CSS/JavaScript** (frontend), **SQLite** (local database), and three local AI/NLP engines:

1. **Computer Vision (OCR)**: `RapidOCR` (`rapidocr-onnxruntime`) extracts text from `.jpg`, `.jpeg`, and `.png` resume images.
2. **Classical NLP & Parsing**: `pdfminer.six`, `docx2txt`, and `spaCy` (`en_core_web_sm`) extract raw text, contact info, and entities from `.pdf` and `.docx` resumes.
3. **Transformer Embeddings & Semantic Matching**: `SentenceTransformers` (`all-MiniLM-L6-v2`) + `scikit-learn` (`cosine_similarity`) power 36-role career prediction, Job Description ATS scoring, batch candidate ranking, and interview question retrieval.

```text
Resume Upload (PDF / DOCX / JPG / PNG)
   │
   ├─► PDF  ──► pdfminer.six + pyresparser (spaCy en_core_web_sm)
   ├─► DOCX ──► docx2txt + pyresparser
   └─► IMG  ──► RapidOCR (DBNet + CRNN) + spaCy Matcher
   │
   ▼
Extracted Text + Profile
   │
   ▼
SentenceTransformer (all-MiniLM-L6-v2) ──► 384-d Vector Embedding
   │
   ├─► Cosine Similarity vs 36 Role Profiles ──► Top Role Fits
   ├─► Cosine Similarity vs Target JD        ──► Semantic ATS Score & Skill Gap
   ├─► Cosine Similarity vs Question Bank    ──► Tailored Interview Questions
   └─► Regex + Heuristic Audits              ──► Impact, Health, 4-Week Roadmap
   │
   ▼
SQLite (cv.db) + FastAPI JSON ──► Main Web UI & Separate AI Performance Window
```

---

## 2. Glossary of AI/ML & Technical Terms

| Term | Meaning in This Project |
| :--- | :--- |
| **SentenceTransformer (`all-MiniLM-L6-v2`)** | A lightweight pretrained Transformer neural network (~90 MB) that converts sentences/documents into **384-dimensional dense vectors** capturing semantic meaning rather than exact keywords. |
| **Dense Vector Embedding (384-d)** | A list of 384 floating-point numbers representing the meaning of a resume or job description so mathematically similar texts lie close together in vector space. |
| **Cosine Similarity** | Measures the angle between two normalized vectors ($-1$ to $+1$). Used to compare a resume vector against 36 role profiles, a Target Job Description, and the interview question bank. |
| **Semantic ATS (Applicant Tracking System) Score** | A `0–100%` score combining **60% semantic similarity** (meaning match) + **40% JD keyword skill coverage** (exact technical skill match). |
| **Overall AI Score** | Blended headline score: `0.45 * ats_score + 0.30 * top_role_score + 0.25 * resume_score` when a JD is provided, or `0.55 * top_role_score + 0.45 * resume_score` without a JD. |
| **RapidOCR (`rapidocr-onnxruntime`)** | A local Deep Learning OCR engine using **DBNet** (text detection CNN) and **CRNN** (character recognition) running on ONNX Runtime to read `.jpg`/`.jpeg`/`.png` resumes without external binaries. |
| **spaCy (`en_core_web_sm`)** | A Python NLP library used for tokenization, part-of-speech tagging, noun chunks, and `Matcher` rules to extract candidate names and skills. |
| **Quantified Metrics** | Measurable numbers/outcomes inside resume bullets (e.g., `40%`, `500+ users`, `10k+ records`, `20ms`, `$2,000`). Indicates concrete impact to recruiters and ATS filters. |
| **Strong Action Verbs** | Active leadership/engineering verbs (e.g., `architected`, `built`, `optimized`, `automated`, `deployed`) contrasted against weak passive phrases (e.g., `worked on`, `responsible for`). |
| **Top-1 / Top-3 Accuracy** | Evaluation metrics on the 36-role benchmark: **Top-1** checks if the #1 predicted role matches ground truth; **Top-3** checks if the true role appears in the top 3 predictions. |
| **Weighted Precision, Recall & F1-Score** | `scikit-learn` classification metrics computed across the 36 benchmark samples (`precision_recall_fscore_support`). |
| **SQLite (`cv.db`)** | A serverless, file-based SQL database stored locally in `App/cv.db` that persists the `analyses` table for the **History** tab across restarts. |
| **Model Warmup (`@app.on_event("startup")`)** | Preloads `spaCy`, `RapidOCR`, and `all-MiniLM-L6-v2` (plus pre-computed role/question embeddings) when the server boots so individual uploads run in ~375 ms. |

---

## 3. Project Files & Functions Reference

### A. `App/App.py`
Server entrypoint that launches the FastAPI app (`web_server:app`) via `uvicorn.run(...)` on `127.0.0.1:8000`.

---

### B. `App/local_ai.py` (Local Semantic AI Engine)
Contains `ROLE_PROFILES` (**36** tech & non-tech career roles), `SKILL_PATTERNS` (regex taxonomy), `SKILL_CATEGORIES`, `STRONG_ACTION_VERBS`, `WEAK_PHRASES`, `INTERVIEW_QUESTION_BANK`, and `BENCHMARK_SAMPLES`:

- **`load_embedding_model()`** (`@lru_cache`): Loads and caches `SentenceTransformer("all-MiniLM-L6-v2")` once per process.
- **`_get_role_embeddings()`** (`@lru_cache`): Pre-encodes all 36 role descriptions once so requests don't re-encode static text.
- **`_get_question_embeddings()`** (`@lru_cache`): Pre-encodes the interview question bank once.
- **`encode_text(text)`**: Encodes a single string into a normalized 384-d embedding vector.
- **`extract_canonical_skills(text)`**: Matches normalized skill names from `text` using `SKILL_PATTERNS`.
- **`_cosine_pct(vec_a, vec_b)`**: Converts raw cosine similarity into an intuitive `0–100%` percentage.
- **`predict_top_roles(resume_text, top_k=3, resume_vec=None)`**: Ranks all 36 roles by `0.65 * semantic_pct + 0.35 * core_skill_coverage`, returning matched and missing core skills per role.
- **`compute_ats_match(resume_text, jd_text, resume_vec=None)`**: Computes `ats_score`, `semantic_pct`, `keyword_coverage_pct`, `matched_skills`, and `missing_skills` against a Job Description.
- **`analyze_action_verbs_and_impact(resume_text)`**: Detects strong action verbs, weak/passive phrases, and quantified metrics (`%`, `$`, `₹`, `k+`, `users`, `ms`, etc.).
- **`compute_resume_health(resume_text)`**: Calculates `word_count`, `vocab_richness_pct`, `reading_time_sec`, and section completeness (`Summary/Objective`, `Education`, `Experience/Internships`, `Projects`, `Skills`, `Achievements/Certifications`).
- **`recommend_interview_questions(resume_text, top_role, missing_skills, top_k=5)`**: Uses cosine similarity to retrieve the most relevant technical/behavioral questions and answer tips.
- **`group_skills_by_category(skills)`**: Groups extracted skills into `Languages`, `AI / ML & Data`, `Web & Mobile`, `Cloud & DevOps`, `Databases`, and `Other / Domain`.
- **`generate_upskilling_roadmap(primary_role, missing_skills, impact)`**: Generates a 4-week actionable learning & resume improvement plan.
- **`build_markdown_report(...)`**: Formats the complete analysis, interview prep, and 4-week roadmap into a downloadable `.md` report.
- **`evaluate_model_benchmark()`** (`@lru_cache`): Evaluates `predict_top_roles` across the 36 labeled `BENCHMARK_SAMPLES` using `scikit-learn` (`accuracy_score`, `precision_recall_fscore_support`).

---

### C. `App/web_server.py` (FastAPI Backend & REST API)
- **Database & Startup**:
  - `get_db()`: Opens a SQLite connection to `App/cv.db` with `sqlite3.Row`.
  - `init_db()`: Creates the `analyses` table if it does not exist.
  - `warmup_models()`: Runs on startup to cache `spacy.load("en_core_web_sm")`, pre-compute role/question embeddings, and initialize `RapidOCR()`.
- **Parsing & Scoring Helpers**:
  - `extract_pdf_text(file_path)`: Extracts full text from PDF files using `pdfminer.six`.
  - `extract_image_text(file_path)`: Runs `RapidOCR` on `.jpg`/`.jpeg`/`.png` images to extract text lines.
  - `parse_profile_from_text(text)`: Extracts name, email, phone, and skills from OCR text using `spaCy` + `pyresparser.utils`.
  - `_clean_candidate_name(raw_name, resume_text)`: Prevents job-title words (e.g., `"Stack Software"`) from replacing the candidate's actual name.
  - `_extract_resume_and_profile(save_path, ext)`: Unified parser supporting `.pdf`, `.docx`, `.jpg`, `.jpeg`, and `.png`.
  - `evaluate_resume_checklist(resume_text, page_count)`: Scores 6 core resume sections (out of 100) and estimates experience level (`Fresher`, `Intermediate`, `Experienced`).
  - `pick_courses(top_role)`: Selects matching course links from `App/Courses.py`.
- **HTTP Routes**:
  - `GET /`: Serves `App/static/index.html`.
  - `GET /ai-performance`: Serves the separate `App/static/ai_performance.html` window.
  - `POST /api/analyze`: Parses an uploaded resume + optional JD, runs `local_ai`, measures `parser_ms` / `ai_inference_ms` / `total_ms`, saves to `cv.db`, and returns JSON.
  - `GET /api/analysis/{analysis_id}`: Returns cached analysis data for the separate AI Performance window.
  - `POST /api/batch-rank`: Accepts multiple resumes + optional JD and returns a ranked candidate leaderboard.
  - `GET /api/model-benchmark`: Returns the 36-role model accuracy, precision, recall, and F1 benchmark.
  - `GET /api/roles`: Returns all 36 supported job positions and their core skills.
  - `GET /api/history`: Returns the 25 most recent saved analyses from `cv.db`.

---

### D. `pyresparser/resume_parser.py` & `App/Courses.py`
- **`pyresparser/resume_parser.py`**: Patched `ResumeParser` to gracefully skip `pyresparser`'s legacy spaCy v2 model directory (which lacks `config.cfg` in spaCy v3) and fall back to `en_core_web_sm`.
- **`App/Courses.py`**: Curated course lists (`ds_course`, `web_course`, `android_course`, `ios_course`, `uiux_course`).

---

### E. `App/static/` (Standard Web UI)
- **`index.html` + `styles.css` + `app.js`**:
  - Obsidian Black (`#07080d`) & Volt Lime (`#eaff96`) UI with hidden scrollbars.
  - `setSelectedResume(file)` & `renderFilePreview(file)`: Drag-and-drop + `DataTransfer` file sync + live responsive preview inside the upload card.
  - `renderResults(data)`: Displays Overall AI Score, Structure Score, Best Role Fit, Experience Level, Categorized Skills, Section Checklist, and Course Recommendations.
  - `addBatchFiles(fileList)` & `renderBatchFileList()`: Cumulative multi-file drag-and-drop queue for Recruiter Batch Ranking.
  - `loadHistory()` & `loadSupportedRoles()`: Populates the History table and 36-role About directory.
- **`ai_performance.html` + `ai_performance.js`**:
  - Separate window (`initPerformanceWindow()`) displaying model telemetry (`model_name`, `384-d` vector dim, `parser_ms`, `ai_inference_ms`), Semantic ATS Match, Top-5 Role Fit bars, Impact & Health Audit, Tailored Interview Questions, 4-Week Upskilling Roadmap, the 36-Role Benchmark table, and `.md` report download.
