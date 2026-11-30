"""Local semantic AI engine for AI Resume Analyzer.

Uses SentenceTransformers (all-MiniLM-L6-v2) and scikit-learn cosine similarity
to provide offline semantic ATS matching, multi-role prediction, action-verb &
impact analysis, resume health metrics, and tailored interview question retrieval.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "all-MiniLM-L6-v2"

# 12 curated role profiles for semantic role matching
ROLE_PROFILES: dict[str, dict[str, Any]] = {
    "Data Scientist": {
        "description": (
            "Data science statistical modeling machine learning python pandas numpy "
            "scikit-learn data visualization exploratory data analysis hypothesis testing "
            "predictive modeling jupyter sql deep learning feature engineering"
        ),
        "core_skills": [
            "python", "pandas", "numpy", "scikit-learn", "sql", "statistics",
            "machine learning", "matplotlib", "seaborn", "data visualization",
        ],
    },
    "Machine Learning Engineer": {
        "description": (
            "Machine learning engineering deep learning pytorch tensorflow neural networks "
            "nlp computer vision model deployment mlops docker fastapi transformers "
            "feature store model optimization inference pipelines"
        ),
        "core_skills": [
            "python", "pytorch", "tensorflow", "scikit-learn", "docker", "mlops",
            "nlp", "transformers", "fastapi", "git",
        ],
    },
    "Full Stack Developer": {
        "description": (
            "Full stack web development frontend backend javascript typescript react "
            "nodejs express django flask postgresql mongodb rest api html css docker git"
        ),
        "core_skills": [
            "javascript", "typescript", "react", "node.js", "html", "css",
            "sql", "rest api", "git", "docker",
        ],
    },
    "Backend Developer": {
        "description": (
            "Backend software engineering server side apis microservices python java "
            "nodejs go django fastapi spring boot postgresql mysql redis docker kubernetes"
        ),
        "core_skills": [
            "python", "java", "sql", "postgresql", "rest api", "docker",
            "redis", "microservices", "git", "linux",
        ],
    },
    "Frontend Developer": {
        "description": (
            "Frontend web development user interface react angular vue nextjs typescript "
            "javascript html5 css3 tailwind responsive design accessibility webpack"
        ),
        "core_skills": [
            "javascript", "typescript", "react", "html", "css", "tailwind",
            "next.js", "responsive design", "git", "rest api",
        ],
    },
    "Data Analyst": {
        "description": (
            "Data analysis business intelligence sql excel power bi tableau reporting "
            "dashboards kpis data cleaning pandas python exploratory analysis"
        ),
        "core_skills": [
            "sql", "excel", "python", "pandas", "power bi", "tableau",
            "statistics", "data visualization", "reporting",
        ],
    },
    "DevOps / Cloud Engineer": {
        "description": (
            "Devops cloud infrastructure aws azure gcp docker kubernetes terraform "
            "ci cd github actions jenkins linux bash monitoring prometheus grafana"
        ),
        "core_skills": [
            "aws", "docker", "kubernetes", "linux", "ci/cd", "terraform",
            "bash", "git", "monitoring", "networking",
        ],
    },
    "Android Developer": {
        "description": (
            "Android mobile app development kotlin java android studio jetpack compose "
            "xml material design firebase room sqlite retrofit mvvm"
        ),
        "core_skills": [
            "kotlin", "java", "android studio", "jetpack compose", "firebase",
            "rest api", "sqlite", "git", "mvvm",
        ],
    },
    "iOS Developer": {
        "description": (
            "iOS mobile app development swift swiftui uikit xcode core data cocoapods "
            "apple human interface guidelines combine rest api"
        ),
        "core_skills": [
            "swift", "swiftui", "uikit", "xcode", "core data", "rest api", "git",
        ],
    },
    "UI/UX Designer": {
        "description": (
            "User interface user experience design figma adobe xd wireframing prototyping "
            "user research usability testing design systems interaction design"
        ),
        "core_skills": [
            "figma", "wireframing", "prototyping", "user research", "usability testing",
            "design systems", "adobe xd", "accessibility",
        ],
    },
    "Cybersecurity Analyst": {
        "description": (
            "Cybersecurity information security network security vulnerability assessment "
            "penetration testing siem wireshark linux python owasp incident response"
        ),
        "core_skills": [
            "network security", "linux", "python", "wireshark", "siem",
            "vulnerability assessment", "owasp", "cryptography",
        ],
    },
    "QA / Test Automation Engineer": {
        "description": (
            "Quality assurance software testing test automation selenium playwright cypress "
            "pytest junit api testing postman ci cd bug tracking jira"
        ),
        "core_skills": [
            "selenium", "playwright", "pytest", "api testing", "postman",
            "python", "java", "ci/cd", "jira",
        ],
    },
}

# Canonical skill -> regex patterns for accurate extraction
SKILL_PATTERNS: dict[str, str] = {
    "python": r"\bpython\b",
    "java": r"\bjava\b",
    "javascript": r"\b(?:javascript|js)\b",
    "typescript": r"\b(?:typescript|ts)\b",
    "c++": r"\bc\+\+\b",
    "c#": r"\bc#\b",
    "go": r"\bgolang\b|\bgo\b",
    "sql": r"\bsql\b",
    "mysql": r"\bmysql\b",
    "postgresql": r"\b(?:postgresql|postgres)\b",
    "mongodb": r"\bmongodb\b",
    "redis": r"\bredis\b",
    "sqlite": r"\bsqlite\b",
    "nosql": r"\bnosql\b",
    "html": r"\bhtml5?\b",
    "css": r"\bcss3?\b",
    "tailwind": r"\btailwind(?:\s*css)?\b",
    "react": r"\breact(?:\.?js)?\b",
    "next.js": r"\bnext\.?js\b",
    "angular": r"\bangular\b",
    "vue": r"\bvue(?:\.?js)?\b",
    "node.js": r"\bnode\.?js\b",
    "express": r"\bexpress(?:\.?js)?\b",
    "django": r"\bdjango\b",
    "flask": r"\bflask\b",
    "fastapi": r"\bfastapi\b",
    "spring boot": r"\bspring\s*boot\b",
    "rest api": r"\brest(?:ful)?\s*apis?\b",
    "microservices": r"\bmicroservices?\b",
    "pandas": r"\bpandas\b",
    "numpy": r"\bnumpy\b",
    "scikit-learn": r"\b(?:scikit-learn|sklearn)\b",
    "tensorflow": r"\btensorflow\b",
    "pytorch": r"\bpytorch\b",
    "machine learning": r"\bmachine\s*learning\b",
    "deep learning": r"\bdeep\s*learning\b",
    "nlp": r"\b(?:nlp|natural\s*language\s*processing)\b",
    "transformers": r"\btransformers\b",
    "mlops": r"\bmlops\b",
    "statistics": r"\bstatistics?\b",
    "matplotlib": r"\bmatplotlib\b",
    "seaborn": r"\bseaborn\b",
    "data visualization": r"\bdata\s*visualization\b",
    "power bi": r"\bpower\s*bi\b",
    "tableau": r"\btableau\b",
    "excel": r"\bexcel\b",
    "aws": r"\b(?:aws|amazon\s*web\s*services)\b",
    "azure": r"\bazure\b",
    "gcp": r"\b(?:gcp|google\s*cloud)\b",
    "docker": r"\bdocker\b",
    "kubernetes": r"\b(?:kubernetes|k8s)\b",
    "terraform": r"\bterraform\b",
    "ci/cd": r"\bci\s*/?\s*cd\b",
    "linux": r"\blinux\b",
    "bash": r"\bbash\b",
    "git": r"\bgit\b",
    "kotlin": r"\bkotlin\b",
    "android studio": r"\bandroid\s*studio\b",
    "jetpack compose": r"\bjetpack\s*compose\b",
    "swift": r"\bswift\b",
    "swiftui": r"\bswiftui\b",
    "uikit": r"\buikit\b",
    "xcode": r"\bxcode\b",
    "firebase": r"\bfirebase\b",
    "figma": r"\bfigma\b",
    "adobe xd": r"\badobe\s*xd\b",
    "wireframing": r"\bwirefram(?:ing|es?)\b",
    "prototyping": r"\bprototyp(?:ing|es?)\b",
    "user research": r"\buser\s*research\b",
    "usability testing": r"\busability\s*testing\b",
    "design systems": r"\bdesign\s*systems?\b",
    "accessibility": r"\baccessibility\b",
    "selenium": r"\bselenium\b",
    "playwright": r"\bplaywright\b",
    "pytest": r"\bpytest\b",
    "postman": r"\bpostman\b",
    "api testing": r"\bapi\s*testing\b",
    "jira": r"\bjira\b",
    "wireshark": r"\bwireshark\b",
    "siem": r"\bsiem\b",
    "owasp": r"\bowasp\b",
    "network security": r"\bnetwork\s*security\b",
    "vulnerability assessment": r"\bvulnerability\s*assessment\b",
    "cryptography": r"\bcryptography\b",
    "monitoring": r"\bmonitoring\b",
    "networking": r"\bnetworking\b",
    "reporting": r"\breporting\b",
    "mvvm": r"\bmvvm\b",
    "core data": r"\bcore\s*data\b",
    "responsive design": r"\bresponsive\s*design\b",
}

STRONG_ACTION_VERBS = {
    "architected", "automated", "built", "created", "delivered", "designed",
    "developed", "deployed", "engineered", "enhanced", "established", "executed",
    "implemented", "improved", "increased", "integrated", "launched", "led",
    "migrated", "optimized", "orchestrated", "reduced", "refactored", "resolved",
    "scaled", "spearheaded", "streamlined", "tested", "trained",
}

WEAK_PHRASES = [
    "worked on",
    "responsible for",
    "helped with",
    "assisted in",
    "duties included",
    "tasked with",
    "participated in",
]

INTERVIEW_QUESTION_BANK: list[dict[str, str]] = [
    {
        "topic": "Python & Backend APIs",
        "question": "How do you design a scalable REST API, and how do you handle validation, pagination, and error handling?",
        "tip": "Mention HTTP status codes, schema validation (e.g., Pydantic), indexing, and rate limiting.",
    },
    {
        "topic": "SQL & Databases",
        "question": "Explain the difference between INNER JOIN, LEFT JOIN, and how database indexes speed up queries.",
        "tip": "Discuss B-tree indexes, query plans (EXPLAIN), and trade-offs on write performance.",
    },
    {
        "topic": "Machine Learning & Evaluation",
        "question": "How do you prevent overfitting in a machine learning model, and which metrics do you choose for imbalanced datasets?",
        "tip": "Cover cross-validation, regularization, precision/recall, F1-score, and ROC-AUC.",
    },
    {
        "topic": "NLP & Embeddings",
        "question": "How do sentence embeddings and cosine similarity improve keyword matching in text retrieval systems?",
        "tip": "Contrast sparse bag-of-words/TF-IDF with dense vector representations that capture synonyms and context.",
    },
    {
        "topic": "Frontend & React",
        "question": "How do you manage state and optimize re-renders in a modern React or SPA application?",
        "tip": "Explain component state vs. global state, memoization, and lazy loading.",
    },
    {
        "topic": "Docker & Cloud Deployment",
        "question": "What is the difference between a Docker image and a container, and how do you keep production images small and secure?",
        "tip": "Mention multi-stage builds, .dockerignore, non-root users, and environment variables.",
    },
    {
        "topic": "Data Structures & Problem Solving",
        "question": "Walk through a challenging bug or performance bottleneck you solved in one of your projects.",
        "tip": "Use the STAR method: Situation, Task, Action (profiling/debugging), and measurable Result.",
    },
    {
        "topic": "System Design & Architecture",
        "question": "If traffic to your web application grew 10x overnight, what parts of the architecture would you scale first?",
        "tip": "Discuss caching (Redis), database read replicas, load balancing, and async queues.",
    },
    {
        "topic": "Mobile Development",
        "question": "How do you handle offline storage, background tasks, and lifecycle state in mobile apps?",
        "tip": "Reference local persistence (SQLite/Room/Core Data), async threads, and architecture patterns (MVVM).",
    },
    {
        "topic": "UI/UX & Product Thinking",
        "question": "How do you validate whether a UI redesign actually improved user experience?",
        "tip": "Talk about usability testing, task completion rate, accessibility (WCAG), and user feedback loops.",
    },
    {
        "topic": "Testing & Quality Assurance",
        "question": "How do you structure unit, integration, and end-to-end tests in a CI/CD pipeline?",
        "tip": "Explain the testing pyramid, mocking external services, and automated regression checks.",
    },
    {
        "topic": "Security Best Practices",
        "question": "What are the most common web application vulnerabilities (OWASP Top 10) and how do you mitigate them?",
        "tip": "Cover SQL injection (parameterized queries), XSS, CSRF, and secure secret management.",
    },
]


@lru_cache(maxsize=1)
def load_embedding_model():
    """Load and cache the SentenceTransformer model once per process."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


@lru_cache(maxsize=1)
def _get_role_embeddings():
    """Pre-compute and cache embeddings for all 12 static role profiles."""
    model = load_embedding_model()
    role_names = list(ROLE_PROFILES.keys())
    role_texts = [ROLE_PROFILES[r]["description"] for r in role_names]
    vecs = model.encode(role_texts, normalize_embeddings=True)
    return role_names, vecs


@lru_cache(maxsize=1)
def _get_question_embeddings():
    """Pre-compute and cache embeddings for the interview question bank."""
    model = load_embedding_model()
    q_texts = [f"{q['topic']}: {q['question']}" for q in INTERVIEW_QUESTION_BANK]
    return model.encode(q_texts, normalize_embeddings=True)


def encode_text(text: str):
    """Encode a single text string with the cached embedding model."""
    model = load_embedding_model()
    return model.encode([text], normalize_embeddings=True)[0]


def extract_canonical_skills(text: str) -> list[str]:
    """Extract normalized skills from arbitrary text using regex taxonomy."""
    lowered = text.lower()
    found = [
        skill
        for skill, pattern in SKILL_PATTERNS.items()
        if re.search(pattern, lowered)
    ]
    return sorted(found)


def _cosine_pct(vec_a, vec_b) -> float:
    """Convert raw cosine similarity into an intuitive 0-100 percentage."""
    sim = float(cosine_similarity([vec_a], [vec_b])[0][0])
    # MiniLM cosine similarity on related text typically falls in [0.15, 0.85]
    scaled = max(0.0, min(100.0, (sim - 0.10) / 0.70 * 100.0))
    return round(scaled, 1)


def predict_top_roles(resume_text: str, top_k: int = 3, resume_vec=None) -> list[dict[str, Any]]:
    """Rank all curated roles by semantic similarity to the resume."""
    role_names, role_vecs = _get_role_embeddings()
    if resume_vec is None:
        resume_vec = encode_text(resume_text)

    resume_skills = set(extract_canonical_skills(resume_text))
    results: list[dict[str, Any]] = []

    for name, vec in zip(role_names, role_vecs):
        core = ROLE_PROFILES[name]["core_skills"]
        matched = [s for s in core if s in resume_skills]
        missing = [s for s in core if s not in resume_skills]
        sem_score = _cosine_pct(resume_vec, vec)
        skill_bonus = (len(matched) / max(len(core), 1)) * 100.0
        blended = round(0.65 * sem_score + 0.35 * skill_bonus, 1)
        results.append(
            {
                "role": name,
                "score_pct": min(100.0, blended),
                "semantic_pct": sem_score,
                "matched_skills": matched,
                "missing_skills": missing,
            }
        )

    results.sort(key=lambda item: item["score_pct"], reverse=True)
    return results[:top_k]


def compute_ats_match(resume_text: str, jd_text: str, resume_vec=None) -> dict[str, Any]:
    """Compute semantic ATS match and skill gap between resume and job description."""
    if resume_vec is None:
        resume_vec = encode_text(resume_text)
    jd_vec = encode_text(jd_text)
    semantic_pct = _cosine_pct(resume_vec, jd_vec)

    resume_skills = set(extract_canonical_skills(resume_text))
    jd_skills = extract_canonical_skills(jd_text)

    matched = [s for s in jd_skills if s in resume_skills]
    missing = [s for s in jd_skills if s not in resume_skills]

    if jd_skills:
        kw_pct = round(len(matched) / len(jd_skills) * 100.0, 1)
        ats_score = round(0.60 * semantic_pct + 0.40 * kw_pct, 1)
    else:
        kw_pct = semantic_pct
        ats_score = semantic_pct

    return {
        "ats_score": min(100.0, ats_score),
        "semantic_pct": semantic_pct,
        "keyword_coverage_pct": kw_pct,
        "matched_skills": matched,
        "missing_skills": missing,
    }


def analyze_action_verbs_and_impact(resume_text: str) -> dict[str, Any]:
    """Audit action verbs, passive phrasing, and quantified impact metrics."""
    lowered = resume_text.lower()
    words = re.findall(r"\b[a-z]+\b", lowered)
    found_verbs = sorted({w for w in words if w in STRONG_ACTION_VERBS})
    found_weak = [p for p in WEAK_PHRASES if p in lowered]

    metrics = re.findall(
        r"\b\d+(?:\.\d+)?%|\$\d+(?:,\d+)*(?:\.\d+)?|\b\d+\+?\s*(?:users|clients|ms|x|projects|records|hours|days)\b",
        lowered,
    )

    lines = [ln.strip() for ln in resume_text.splitlines() if ln.strip()]
    weak_lines = [
        ln for ln in lines
        if any(phrase in ln.lower() for phrase in WEAK_PHRASES)
    ][:5]

    return {
        "strong_verbs": found_verbs,
        "weak_phrases": found_weak,
        "quantified_metrics": metrics[:10],
        "metric_count": len(metrics),
        "weak_lines": weak_lines,
    }


def compute_resume_health(resume_text: str) -> dict[str, Any]:
    """Compute readability, length, and section-completeness diagnostics."""
    words = re.findall(r"\b\w+\b", resume_text)
    word_count = len(words)
    unique_words = len({w.lower() for w in words})
    vocab_richness = round((unique_words / max(word_count, 1)) * 100.0, 1)
    reading_time_sec = max(15, round(word_count / 3.5))

    lowered = resume_text.lower()
    sections = {
        "Summary / Objective": any(k in lowered for k in ("objective", "summary", "profile")),
        "Education": any(k in lowered for k in ("education", "university", "college", "b.tech", "b.sc", "degree")),
        "Experience / Internships": any(k in lowered for k in ("experience", "internship", "employment", "work history")),
        "Projects": "project" in lowered,
        "Skills": "skill" in lowered,
        "Achievements / Certifications": any(k in lowered for k in ("achievement", "certification", "certificate", "award")),
    }
    completeness_pct = round(sum(sections.values()) / len(sections) * 100.0, 1)

    return {
        "word_count": word_count,
        "vocab_richness_pct": vocab_richness,
        "reading_time_sec": reading_time_sec,
        "sections": sections,
        "completeness_pct": completeness_pct,
    }


def recommend_interview_questions(
    resume_text: str,
    top_role: str,
    missing_skills: list[str],
    top_k: int = 5,
) -> list[dict[str, str]]:
    """Retrieve the most relevant interview questions using semantic similarity."""
    query = f"Target role: {top_role}. Missing skills: {', '.join(missing_skills)}. Resume: {resume_text[:1200]}"
    query_vec = encode_text(query)
    q_vecs = _get_question_embeddings()
    sims = cosine_similarity([query_vec], q_vecs)[0]

    ranked = sorted(
        zip(sims, INTERVIEW_QUESTION_BANK),
        key=lambda pair: float(pair[0]),
        reverse=True,
    )
    return [item for _, item in ranked[:top_k]]


def build_markdown_report(
    candidate_name: str,
    top_roles: list[dict[str, Any]],
    ats_result: dict[str, Any] | None,
    impact: dict[str, Any],
    health: dict[str, Any],
    questions: list[dict[str, str]],
) -> str:
    """Build a downloadable Markdown summary report of the local AI analysis."""
    lines = [
        f"# AI Resume Analysis Report — {candidate_name or 'Candidate'}",
        "",
        "## Top Predicted Roles",
    ]
    for r in top_roles:
        lines.append(
            f"- **{r['role']}**: {r['score_pct']}% match "
            f"(Missing: {', '.join(r['missing_skills']) or 'None'})"
        )

    if ats_result:
        lines.extend([
            "",
            "## Job Description ATS Match",
            f"- **Overall ATS Score**: {ats_result['ats_score']}%",
            f"- **Semantic Similarity**: {ats_result['semantic_pct']}%",
            f"- **Matched Skills**: {', '.join(ats_result['matched_skills']) or 'None'}",
            f"- **Missing Skills**: {', '.join(ats_result['missing_skills']) or 'None'}",
        ])

    lines.extend([
        "",
        "## Resume Health & Impact",
        f"- **Word Count**: {health['word_count']} words (~{health['reading_time_sec']}s read)",
        f"- **Section Completeness**: {health['completeness_pct']}%",
        f"- **Strong Action Verbs Found**: {', '.join(impact['strong_verbs']) or 'None'}",
        f"- **Quantified Metrics Found**: {impact['metric_count']}",
        "",
        "## Tailored Interview Questions",
    ])
    for idx, q in enumerate(questions, start=1):
        lines.append(f"{idx}. **[{q['topic']}]** {q['question']}  \n   *Tip:* {q['tip']}")

    return "\n".join(lines)
