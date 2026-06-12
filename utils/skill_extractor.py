"""
skill_extractor.py
Utility functions for extracting technical skills from resume and
job description text.
"""

import re
from typing import List, Set


# Master list of common technical skills to search for.
COMMON_SKILLS: List[str] = [
    "Python",
    "SQL",
    "Excel",
    "Tableau",
    "Power BI",
    "AWS",
    "Azure",
    "GCP",
    "Machine Learning",
    "Deep Learning",
    "NLP",
    "Data Analysis",
    "Java",
    "C++",
    "JavaScript",
    "React",
    "Node.js",
    "Docker",
    "Kubernetes",
    "Git",
    "Linux",
    "Hadoop",
    "Spark",
]


def _build_pattern(skill: str) -> re.Pattern:
    """
    Build a case-insensitive regex pattern for a skill that matches
    whole words/phrases, handling special characters like '++' and '.'.

    Args:
        skill (str): The skill keyword/phrase.

    Returns:
        re.Pattern: Compiled regex pattern.
    """
    escaped = re.escape(skill)
    # For skills with special chars (C++, Node.js, Power BI), use loose
    # boundaries since \b doesn't work well around symbols like '+'.
    if re.search(r"[^\w\s]", skill):
        pattern = r"(?<![A-Za-z0-9])" + escaped + r"(?![A-Za-z0-9])"
    else:
        pattern = r"\b" + escaped + r"\b"
    return re.compile(pattern, re.IGNORECASE)


def extract_skills(text: str, skill_list: List[str] = None) -> List[str]:
    """
    Extract recognized technical skills found within a block of text.

    Args:
        text (str): The text to search (resume or job description).
        skill_list (List[str], optional): Custom list of skills to search
            for. Defaults to COMMON_SKILLS.

    Returns:
        List[str]: Sorted list of unique skills found in the text,
            preserving the canonical capitalization from skill_list.
    """
    if not text:
        return []

    skills_to_check = skill_list if skill_list is not None else COMMON_SKILLS
    found: Set[str] = set()

    for skill in skills_to_check:
        pattern = _build_pattern(skill)
        if pattern.search(text):
            found.add(skill)

    return sorted(found)


def find_missing_skills(resume_skills: List[str], jd_skills: List[str]) -> List[str]:
    """
    Determine which skills are required by the job description but
    not present in the resume.

    Args:
        resume_skills (List[str]): Skills found in the resume.
        jd_skills (List[str]): Skills found in the job description.

    Returns:
        List[str]: Sorted list of skills present in the job description
            but missing from the resume.
    """
    resume_set = set(resume_skills)
    jd_set = set(jd_skills)
    missing = jd_set - resume_set
    return sorted(missing)
