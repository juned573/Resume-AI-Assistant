"""Resume parsing, analysis, chunking and skill matching (no ML dependencies)."""

import io
import re

from pypdf import PdfReader


# ---------------- PDF loading ---------------- #

ICON_PLACEHOLDERS = (
    "/external-link-alt",
    "/github",
    "/linkedin-in",
    "/envelope",
    "/phone-alt",
    "/map-marker-alt",
)


def clean_text(text: str) -> str:
    """Clean text extracted from a PDF while keeping line breaks."""
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    for placeholder in ICON_PLACEHOLDERS:
        text = text.replace(placeholder, "")
    return text.strip()


def load_resume(pdf_bytes: bytes) -> str:
    """Read a PDF resume from bytes and return cleaned text."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return clean_text(text)


# ---------------- Chunking ---------------- #

def chunk_text(text: str, chunk_size: int = 350, overlap: int = 75) -> list[str]:
    """Split the resume into overlapping character chunks."""
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += chunk_size - overlap
    return chunks


# ---------------- Skills ---------------- #

COMMON_SKILLS = [
    "Python", "Java", "C", "C++", "C#", "JavaScript", "TypeScript",
    "HTML", "CSS", "React", "Angular", "Vue",
    "Spring Boot", "Spring Security", "Spring", "Node.js", "Express",
    "Flask", "FastAPI", "Django",
    "SQL", "MySQL", "PostgreSQL", "MongoDB", "Redis",
    "Docker", "Kubernetes", "Git", "GitHub", "CI/CD", "Jenkins",
    "AWS", "Azure", "GCP",
    "REST API", "RESTful APIs", "Microservices",
    "TensorFlow", "PyTorch", "Scikit-learn", "Pandas", "NumPy",
    "Machine Learning", "Deep Learning", "NLP", "Computer Vision",
    "Linux", "Kafka", "FAISS", "LangChain",
]


def _skill_pattern(skill: str) -> re.Pattern:
    # Whole-word match so "C" doesn't match every word with a "c",
    # and "Java" doesn't match "JavaScript".
    return re.compile(
        r"(?<![A-Za-z0-9+#.])" + re.escape(skill) + r"(?![A-Za-z0-9+#])",
        re.IGNORECASE,
    )


_SKILL_PATTERNS = {skill: _skill_pattern(skill) for skill in COMMON_SKILLS}


def extract_skills(text: str) -> list[str]:
    return sorted(skill for skill, pat in _SKILL_PATTERNS.items() if pat.search(text))


# ---------------- Resume insights ---------------- #

def analyze_resume(text: str) -> dict:
    detected = extract_skills(text)

    def count(pattern: str) -> int:
        return len(re.findall(pattern, text, re.IGNORECASE))

    return {
        "Skills": len(detected),
        "Projects": count(r"PROJECT"),
        "Experience": count(r"EXPERIENCE"),
        "Education": count(r"EDUCATION"),
        "Certificates": count(r"CERTIFICATION|CERTIFICATIONS|CERTIFICATE"),
        "Detected Skills": detected,
    }


def skill_match(resume_text: str, job_description: str) -> dict:
    resume_skills = set(extract_skills(resume_text))
    jd_skills = extract_skills(job_description)
    matched = [s for s in jd_skills if s in resume_skills]
    missing = [s for s in jd_skills if s not in resume_skills]
    score = (len(matched) / len(jd_skills) * 100) if jd_skills else 100.0
    return {"matched": matched, "missing": missing, "skill_score": score}


def recommendation(score: float) -> tuple[str, str]:
    if score >= 85:
        return "success", "Excellent match! The resume aligns very well with the job description."
    if score >= 70:
        return "info", "Good match. A few additional skills could strengthen the application."
    return "warning", "The resume could be improved by adding more relevant skills and experience."
