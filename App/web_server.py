"""FastAPI web server for BROHUHA AI Resume Analyzer."""

from __future__ import annotations

import datetime
import io
import os
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

import docx2txt
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pdfminer.converter import TextConverter
from pdfminer.layout import LAParams
from pdfminer.pdfinterp import PDFPageInterpreter, PDFResourceManager
from pdfminer.pdfpage import PDFPage
from pyresparser import ResumeParser, utils as pyres_utils
from rapidocr_onnxruntime import RapidOCR
from spacy.matcher import Matcher

from Courses import (
    android_course,
    ds_course,
    ios_course,
    uiux_course,
    web_course,
)
from local_ai import (
    MODEL_NAME,
    ROLE_PROFILES,
    _get_question_embeddings,
    _get_role_embeddings,
    analyze_action_verbs_and_impact,
    build_markdown_report,
    compute_ats_match,
    compute_resume_health,
    encode_text,
    evaluate_model_benchmark,
    extract_canonical_skills,
    generate_upskilling_roadmap,
    group_skills_by_category,
    predict_top_roles,
    recommend_interview_questions,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
LOGO_DIR = BASE_DIR / "Logo"
UPLOAD_DIR = BASE_DIR / "Uploaded_Resumes"
DB_PATH = BASE_DIR / "cv.db"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="BROHUHA AI Resume Analyzer", version="2.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/logo", StaticFiles(directory=str(LOGO_DIR)), name="logo")

ANALYSIS_CACHE: dict[str, dict[str, Any]] = {}
OCR_ENGINE: RapidOCR | None = None
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".jpg", ".jpeg", ".png"}


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY,
                candidate_name TEXT,
                email TEXT,
                phone TEXT,
                page_count INTEGER,
                predicted_role TEXT,
                resume_score INTEGER,
                ats_score REAL,
                skills TEXT,
                pdf_name TEXT,
                created_at TEXT
            )
            """
        )
        conn.commit()


init_db()


@app.on_event("startup")
def warmup_models() -> None:
    """Preload embedding model, OCR engine, static vectors, and cache spaCy load."""
    global OCR_ENGINE
    import functools
    import spacy

    spacy.load = functools.lru_cache(maxsize=4)(spacy.load)
    spacy.load("en_core_web_sm")
    _get_role_embeddings()
    _get_question_embeddings()
    OCR_ENGINE = RapidOCR()


def extract_pdf_text(file_path: Path) -> str:
    resource_manager = PDFResourceManager()
    output = io.StringIO()
    converter = TextConverter(resource_manager, output, laparams=LAParams())
    interpreter = PDFPageInterpreter(resource_manager, converter)
    with open(file_path, "rb") as fh:
        for page in PDFPage.get_pages(fh, caching=True, check_extractable=True):
            interpreter.process_page(page)
    text = output.getvalue()
    converter.close()
    output.close()
    return text


def evaluate_resume_checklist(resume_text: str, page_count: int) -> tuple[int, list[dict[str, Any]]]:
    lowered = resume_text.lower()
    checks = [
        ("Career Objective / Summary", any(k in lowered for k in ("objective", "summary", "profile")), 20),
        ("Education Details", any(k in lowered for k in ("education", "university", "college", "degree", "b.tech", "b.sc")), 15),
        ("Experience / Internships", any(k in lowered for k in ("experience", "internship", "employment")), 20),
        ("Projects", "project" in lowered, 20),
        ("Skills Section", "skill" in lowered, 15),
        ("Achievements / Certifications", any(k in lowered for k in ("achievement", "certification", "certificate")), 10),
    ]
    score = 0
    items = []
    for label, present, weight in checks:
        if present:
            score += weight
        items.append({"section": label, "present": present, "weight": weight})

    if page_count == 1:
        exp_level = "Fresher"
    elif page_count == 2:
        exp_level = "Intermediate"
    else:
        exp_level = "Experienced"

    return score, items, exp_level


def pick_courses(top_role: str) -> list[dict[str, str]]:
    role_lower = top_role.lower()
    if "data" in role_lower or "machine learning" in role_lower:
        pool = ds_course
    elif "android" in role_lower:
        pool = android_course
    elif "ios" in role_lower:
        pool = ios_course
    elif "ui" in role_lower or "ux" in role_lower:
        pool = uiux_course
    else:
        pool = web_course
    return [{"title": name, "url": url} for name, url in pool[:6]]


@app.get("/")
async def serve_home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/ai-performance")
async def serve_ai_performance():
    return FileResponse(STATIC_DIR / "ai_performance.html")


def extract_image_text(file_path: Path) -> str:
    """Run RapidOCR deep learning OCR on a JPEG/PNG resume image."""
    global OCR_ENGINE
    if OCR_ENGINE is None:
        OCR_ENGINE = RapidOCR()
    result, _ = OCR_ENGINE(str(file_path))
    if not result:
        return ""
    return "\n".join(line[1] for line in result if len(line) >= 2)


def parse_profile_from_text(text: str) -> dict[str, Any]:
    """Extract candidate name, email, phone, and skills from OCR text."""
    import spacy

    nlp = spacy.load("en_core_web_sm")
    doc = nlp(" ".join(text.split()))
    matcher = Matcher(nlp.vocab)
    return {
        "name": pyres_utils.extract_name(doc, matcher=matcher) or "Candidate",
        "email": pyres_utils.extract_email(text) or "Not found",
        "mobile_number": pyres_utils.extract_mobile_number(text, None) or "Not found",
        "skills": [s.title() for s in extract_canonical_skills(text)],
        "no_of_pages": 1,
    }


def _clean_candidate_name(raw_name: str | None, resume_text: str) -> str:
    """Avoid returning job-title words like 'Stack Software' as the candidate's name."""
    bad_tokens = {"stack", "software", "developer", "engineer", "resume", "curriculum", "vitae", "profile"}
    name = (raw_name or "").strip()
    if name and not any(tok in name.lower().split() for tok in bad_tokens):
        return name

    for line in resume_text.splitlines()[:8]:
        cleaned = " ".join(line.strip().split())
        words = cleaned.split()
        if 2 <= len(words) <= 4 and all(w.replace(".", "").isalpha() for w in words):
            if not any(tok in cleaned.lower() for tok in bad_tokens):
                return cleaned.title() if cleaned.isupper() else cleaned
    return name or "Candidate"


def _extract_resume_and_profile(save_path: Path, ext: str) -> tuple[str, dict[str, Any], bool]:
    """Extract raw text, structured profile, and whether OCR was used."""
    if ext == ".pdf":
        parsed = ResumeParser(str(save_path)).get_extracted_data() or {}
        resume_text = extract_pdf_text(save_path)
        return resume_text, parsed, False
    if ext == ".docx":
        parsed = ResumeParser(str(save_path)).get_extracted_data() or {}
        resume_text = docx2txt.process(str(save_path)) or ""
        return resume_text, parsed, False

    resume_text = extract_image_text(save_path)
    if not resume_text.strip():
        raise HTTPException(status_code=400, detail=f"Could not detect readable text in {save_path.name}.")
    parsed = parse_profile_from_text(resume_text)
    return resume_text, parsed, True


@app.post("/api/analyze")
async def analyze_resume(
    file: UploadFile = File(...),
    target_jd: str = Form(""),
):
    ext = Path(file.filename or "").suffix.lower()
    if not file.filename or ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid PDF, DOCX, JPG, JPEG, or PNG file.",
        )

    safe_name = os.path.basename(file.filename)
    save_path = UPLOAD_DIR / safe_name
    content = await file.read()
    with open(save_path, "wb") as f:
        f.write(content)

    total_start = time.perf_counter()

    # Stage 1: Resume parsing (PDF, DOCX, or Image OCR)
    parse_start = time.perf_counter()
    resume_text, parsed, ocr_used = _extract_resume_and_profile(save_path, ext)
    parser_ms = round((time.perf_counter() - parse_start) * 1000, 1)

    # Stage 2: Local semantic AI inference
    ai_start = time.perf_counter()
    resume_vec = encode_text(resume_text)
    top_roles = predict_top_roles(resume_text, top_k=5, resume_vec=resume_vec)
    ats_result = compute_ats_match(resume_text, target_jd, resume_vec=resume_vec) if target_jd.strip() else None
    impact = analyze_action_verbs_and_impact(resume_text)
    health = compute_resume_health(resume_text)

    primary_role = top_roles[0]["role"] if top_roles else "Software Developer"
    gap_skills = ats_result["missing_skills"] if ats_result else (top_roles[0]["missing_skills"] if top_roles else [])
    interview_questions = recommend_interview_questions(resume_text, primary_role, gap_skills, top_k=5)
    roadmap = generate_upskilling_roadmap(primary_role, gap_skills, impact)
    ai_ms = round((time.perf_counter() - ai_start) * 1000, 1)
    total_ms = round((time.perf_counter() - total_start) * 1000, 1)

    page_count = int(parsed.get("no_of_pages") or 1)
    resume_score, checklist, experience_level = evaluate_resume_checklist(resume_text, page_count)
    courses = pick_courses(primary_role)

    candidate_name = _clean_candidate_name(parsed.get("name"), resume_text)
    email = parsed.get("email") or "Not found"
    phone = parsed.get("mobile_number") or "Not found"
    skills = parsed.get("skills") or []
    skill_categories = group_skills_by_category(skills)

    # Blended overall AI score
    top_role_score = top_roles[0]["score_pct"] if top_roles else 50.0
    if ats_result:
        overall_ai_score = round(0.45 * ats_result["ats_score"] + 0.30 * top_role_score + 0.25 * resume_score, 1)
    else:
        overall_ai_score = round(0.55 * top_role_score + 0.45 * resume_score, 1)

    analysis_id = uuid.uuid4().hex[:12]
    created_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report_md = build_markdown_report(
        candidate_name=candidate_name,
        top_roles=top_roles[:3],
        ats_result=ats_result,
        impact=impact,
        health=health,
        questions=interview_questions,
        roadmap=roadmap,
    )

    payload: dict[str, Any] = {
        "analysis_id": analysis_id,
        "created_at": created_at,
        "pdf_name": safe_name,
        "profile": {
            "name": candidate_name,
            "email": email,
            "phone": phone,
            "page_count": page_count,
            "experience_level": experience_level,
            "skills": skills,
            "skill_categories": skill_categories,
        },
        "resume_score": resume_score,
        "checklist": checklist,
        "courses": courses,
        "ai": {
            "overall_ai_score": overall_ai_score,
            "primary_role": primary_role,
            "top_roles": top_roles,
            "ats": ats_result,
            "impact": impact,
            "health": health,
            "interview_questions": interview_questions,
            "roadmap": roadmap,
            "report_md": report_md,
        },
        "performance": {
            "model_name": f"{MODEL_NAME} + RapidOCR" if ocr_used else MODEL_NAME,
            "embedding_dim": 384,
            "parser_ms": parser_ms,
            "ai_inference_ms": ai_ms,
            "total_ms": total_ms,
            "roles_evaluated": len(ROLE_PROFILES),
        },
    }

    ANALYSIS_CACHE[analysis_id] = payload

    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO analyses (id, candidate_name, email, phone, page_count, predicted_role, resume_score, ats_score, skills, pdf_name, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                analysis_id,
                candidate_name,
                email,
                phone,
                page_count,
                primary_role,
                resume_score,
                ats_result["ats_score"] if ats_result else None,
                ", ".join(skills),
                safe_name,
                created_at,
            ),
        )
        conn.commit()

    return JSONResponse(payload)


@app.get("/api/analysis/{analysis_id}")
async def get_analysis(analysis_id: str):
    if analysis_id not in ANALYSIS_CACHE:
        raise HTTPException(status_code=404, detail="Analysis session not found. Please upload a resume first.")
    return JSONResponse(ANALYSIS_CACHE[analysis_id])


@app.get("/api/model-benchmark")
async def get_model_benchmark():
    """Return offline accuracy, precision, recall, and F1 benchmark metrics."""
    return JSONResponse(evaluate_model_benchmark())


@app.get("/api/roles")
async def list_supported_roles():
    """Return all supported job positions and their core skills."""
    return {
        "total_roles": len(ROLE_PROFILES),
        "roles": [
            {"role": name, "core_skills": info["core_skills"]}
            for name, info in ROLE_PROFILES.items()
        ],
    }


@app.get("/api/history")
async def get_analysis_history():
    """Return recent saved resume analyses from SQLite."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, candidate_name, email, predicted_role, resume_score, ats_score, pdf_name, created_at "
            "FROM analyses ORDER BY created_at DESC LIMIT 25"
        ).fetchall()
    return {"items": [dict(r) for r in rows]}


@app.post("/api/batch-rank")
async def batch_rank_resumes(
    files: list[UploadFile] = File(...),
    target_jd: str = Form(""),
):
    """Rank multiple resumes against a Job Description or best role fit."""
    if not files:
        raise HTTPException(status_code=400, detail="Please upload at least one resume.")

    start = time.perf_counter()
    ranked: list[dict[str, Any]] = []

    for upload in files:
        ext = Path(upload.filename or "").suffix.lower()
        if not upload.filename or ext not in ALLOWED_EXTENSIONS:
            continue
        safe_name = os.path.basename(upload.filename)
        save_path = UPLOAD_DIR / safe_name
        with open(save_path, "wb") as f:
            f.write(await upload.read())

        resume_text, parsed, ocr_used = _extract_resume_and_profile(save_path, ext)
        resume_vec = encode_text(resume_text)
        top_roles = predict_top_roles(resume_text, top_k=1, resume_vec=resume_vec)
        primary_role = top_roles[0]["role"] if top_roles else "Software Developer"
        role_score = top_roles[0]["score_pct"] if top_roles else 0.0

        if target_jd.strip():
            ats = compute_ats_match(resume_text, target_jd, resume_vec=resume_vec)
            rank_score = ats["ats_score"]
            matched = ats["matched_skills"]
            missing = ats["missing_skills"]
        else:
            rank_score = role_score
            matched = top_roles[0]["matched_skills"] if top_roles else []
            missing = top_roles[0]["missing_skills"] if top_roles else []

        ranked.append(
            {
                "file_name": safe_name,
                "candidate_name": parsed.get("name") or safe_name,
                "email": parsed.get("email") or "Not found",
                "predicted_role": primary_role,
                "rank_score": rank_score,
                "matched_skills": matched,
                "missing_skills": missing,
                "ocr_used": ocr_used,
            }
        )

    if not ranked:
        raise HTTPException(status_code=400, detail="No valid PDF, DOCX, JPG, or PNG resumes were uploaded.")

    ranked.sort(key=lambda item: item["rank_score"], reverse=True)
    for idx, item in enumerate(ranked, start=1):
        item["rank"] = idx

    return JSONResponse(
        {
            "total_candidates": len(ranked),
            "jd_provided": bool(target_jd.strip()),
            "elapsed_ms": round((time.perf_counter() - start) * 1000, 1),
            "candidates": ranked,
        }
    )
