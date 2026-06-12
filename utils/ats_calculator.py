"""
ats_calculator.py
Utility functions for computing ATS-style match scores between a
resume and a job description using TF-IDF and cosine similarity.
"""

import re
from typing import List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import nltk
    from nltk.corpus import stopwords as nltk_stopwords

    _NLTK_AVAILABLE = True
except ImportError:  # pragma: no cover
    _NLTK_AVAILABLE = False

# Fallback stopword list used if NLTK data is unavailable.
_FALLBACK_STOPWORDS = {
    "the", "and", "a", "an", "in", "on", "for", "to", "of", "with",
    "is", "are", "as", "by", "at", "or", "be", "this", "that", "it",
    "from", "we", "you", "your", "our", "will", "have", "has", "their",
    "they", "i", "us", "etc", "such", "these", "those", "also",
}


def _get_stopwords() -> set:
    """
    Retrieve a set of English stopwords, attempting to use NLTK's
    corpus and falling back to a built-in list if unavailable.

    Returns:
        set: A set of stopword strings.
    """
    if _NLTK_AVAILABLE:
        try:
            return set(nltk_stopwords.words("english"))
        except LookupError:
            try:
                nltk.download("stopwords", quiet=True)
                return set(nltk_stopwords.words("english"))
            except Exception:
                return _FALLBACK_STOPWORDS
    return _FALLBACK_STOPWORDS


def preprocess_text(text: str) -> str:
    """
    Normalize and clean text for TF-IDF vectorization: lowercase,
    remove non-alphanumeric characters, and strip stopwords.

    Args:
        text (str): Raw input text.

    Returns:
        str: Cleaned, lowercase text with stopwords removed.
    """
    if not text:
        return ""

    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\+\#]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    stopwords_set = _get_stopwords()
    tokens = [tok for tok in text.split() if tok not in stopwords_set and len(tok) > 1]
    return " ".join(tokens)


def calculate_ats_score(resume_text: str, job_description: str) -> float:
    """
    Calculate the ATS match score (percentage) between a resume and
    a job description using TF-IDF vectorization and cosine similarity.

    Args:
        resume_text (str): Extracted text from the candidate's resume.
        job_description (str): The job description text.

    Returns:
        float: A similarity score between 0 and 100, rounded to 2
            decimal places. Returns 0.0 if either input is empty.
    """
    if not resume_text or not job_description:
        return 0.0

    clean_resume = preprocess_text(resume_text)
    clean_jd = preprocess_text(job_description)

    if not clean_resume or not clean_jd:
        return 0.0

    try:
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform([clean_resume, clean_jd])
        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    except ValueError:
        return 0.0

    score = round(float(similarity) * 100, 2)
    return max(0.0, min(score, 100.0))


def get_score_category(score: float) -> Tuple[str, str]:
    """
    Map a numeric ATS score to a qualitative category and color.

    Args:
        score (float): ATS score percentage (0-100).

    Returns:
        Tuple[str, str]: A tuple of (category label, hex color code).
    """
    if score >= 75:
        return "Excellent Match", "#2ecc71"
    elif score >= 50:
        return "Good Match", "#f1c40f"
    elif score >= 30:
        return "Fair Match", "#e67e22"
    else:
        return "Poor Match", "#e74c3c"


def generate_strength_analysis(
    resume_skills: List[str],
    jd_skills: List[str],
    missing_skills: List[str],
    ats_score: float,
) -> dict:
    """
    Generate a structured resume strength analysis report.

    Args:
        resume_skills (List[str]): Skills found in the resume.
        jd_skills (List[str]): Skills found in the job description.
        missing_skills (List[str]): Skills required but missing from resume.
        ats_score (float): The computed ATS match score.

    Returns:
        dict: Dictionary with keys 'strengths', 'weaknesses',
            'missing_keywords', and 'suggestions', each mapping to a
            list of strings.
    """
    strengths: List[str] = []
    weaknesses: List[str] = []
    suggestions: List[str] = []

    matched_skills = sorted(set(resume_skills) & set(jd_skills))

    if matched_skills:
        strengths.append(
            f"Your resume matches {len(matched_skills)} skill(s) required by the "
            f"job description: {', '.join(matched_skills)}."
        )
    if ats_score >= 50:
        strengths.append(
            "Your resume has strong overall textual similarity with the job description."
        )
    if resume_skills:
        strengths.append(
            f"Your resume highlights {len(resume_skills)} recognized technical skill(s)."
        )

    if not matched_skills:
        weaknesses.append(
            "No direct skill overlap was found between your resume and the job description."
        )
    if ats_score < 50:
        weaknesses.append(
            "The overall content similarity with the job description is below average, "
            "which may reduce your ATS ranking."
        )
    if missing_skills:
        weaknesses.append(
            f"{len(missing_skills)} skill(s) mentioned in the job description "
            "are not found in your resume."
        )

    if missing_skills:
        suggestions.append(
            "Consider adding relevant experience or projects that demonstrate: "
            + ", ".join(missing_skills) + "."
        )
    suggestions.append(
        "Use exact keywords and phrases from the job description where genuinely "
        "applicable, since ATS systems often perform keyword matching."
    )
    suggestions.append(
        "Quantify your achievements with metrics (%, $, time saved) to strengthen impact."
    )
    suggestions.append(
        "Ensure your resume is in a simple, text-based PDF format (avoid images, "
        "text boxes, or complex tables) for better ATS parsing."
    )
    if ats_score < 75:
        suggestions.append(
            "Tailor your summary/objective section to closely mirror the role's "
            "core responsibilities described in the job description."
        )

    if not strengths:
        strengths.append("Your resume was processed successfully and is ready for review.")
    if not weaknesses:
        weaknesses.append("No major weaknesses detected based on automated keyword analysis.")

    return {
        "strengths": strengths,
        "weaknesses": weaknesses,
        "missing_keywords": missing_skills,
        "suggestions": suggestions,
    }
