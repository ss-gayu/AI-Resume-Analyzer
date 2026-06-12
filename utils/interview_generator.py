"""
interview_generator.py
Utility functions for generating interview preparation questions
(technical and HR) based on the job description and detected skills.
"""

import os
from typing import List, Optional

try:
    from openai import OpenAI
    _OPENAI_AVAILABLE = True
except ImportError:  # pragma: no cover
    _OPENAI_AVAILABLE = False


# Generic technical question templates keyed by skill.
_SKILL_QUESTION_TEMPLATES = {
    "Python": "Explain the difference between lists, tuples, and dictionaries in Python, and when you would use each.",
    "SQL": "Write a SQL query to find duplicate records in a table and explain how you would remove them.",
    "Excel": "How would you use pivot tables and VLOOKUP/XLOOKUP to summarize and analyze a large dataset in Excel?",
    "Tableau": "Walk through how you would design a Tableau dashboard to track key business KPIs.",
    "Power BI": "How do you create relationships between multiple tables in Power BI, and why is the data model important?",
    "AWS": "Describe how you would design a scalable data pipeline using AWS services (e.g., S3, Lambda, Glue).",
    "Azure": "Explain how Azure Data Factory can be used to orchestrate ETL workflows.",
    "GCP": "How would you use BigQuery to run analytics on large-scale datasets efficiently?",
    "Machine Learning": "Explain the bias-variance tradeoff and how it affects model performance.",
    "Deep Learning": "Describe the difference between a CNN and an RNN, and give an example use case for each.",
    "NLP": "How would you approach building a text classification model, including preprocessing steps?",
    "Data Analysis": "Walk through your process for exploratory data analysis (EDA) on a new dataset.",
    "Java": "Explain the concept of object-oriented programming and how it's implemented in Java.",
    "C++": "What is the difference between stack and heap memory allocation in C++?",
    "JavaScript": "Explain closures and asynchronous programming (promises/async-await) in JavaScript.",
    "React": "How does the virtual DOM work in React, and why does it improve performance?",
    "Node.js": "Explain the event loop in Node.js and how it enables non-blocking I/O.",
    "Docker": "What is the difference between a Docker image and a container, and how do you optimize image size?",
    "Kubernetes": "Explain how Kubernetes handles scaling and self-healing of application pods.",
    "Git": "Describe your workflow for resolving merge conflicts in Git.",
    "Linux": "How would you find and kill a process consuming high CPU on a Linux server?",
    "Hadoop": "Explain the role of HDFS and MapReduce in the Hadoop ecosystem.",
    "Spark": "How does Apache Spark achieve faster processing compared to traditional MapReduce?",
}

_GENERIC_TECHNICAL_QUESTIONS = [
    "Walk us through a recent project listed on your resume and the technical challenges you faced.",
    "How do you approach debugging an issue in a production system?",
    "Describe your experience working with version control and collaborative development workflows.",
    "How do you ensure the quality and reliability of your code or analysis before deployment?",
    "What steps would you take to optimize a slow-running query or process?",
]

_HR_QUESTIONS = [
    "Tell us about yourself and why you're interested in this role.",
    "Describe a challenging situation at work and how you handled it.",
    "How do you prioritize tasks when working on multiple projects with tight deadlines?",
    "Where do you see yourself professionally in the next 3-5 years?",
    "Why do you want to work for our company, and what do you know about us?",
]


def _generate_with_openai(job_description: str, api_key: str) -> Optional[dict]:
    """
    Attempt to generate interview questions using the OpenAI API.

    Args:
        job_description (str): The job description text.
        api_key (str): OpenAI API key.

    Returns:
        Optional[dict]: Dictionary with 'technical' and 'hr' question
            lists, or None if generation fails.
    """
    if not _OPENAI_AVAILABLE or not api_key:
        return None

    try:
        client = OpenAI(api_key=api_key)
        prompt = (
            "Based on the following job description, generate exactly 10 technical "
            "interview questions and 5 HR/behavioral interview questions. "
            "Return the result as plain text with two sections titled "
            "'TECHNICAL:' and 'HR:', each containing a numbered list.\n\n"
            f"Job Description:\n{job_description[:3000]}"
        )
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=800,
        )
        content = response.choices[0].message.content

        technical: List[str] = []
        hr: List[str] = []
        current = None
        for line in content.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.upper().startswith("TECHNICAL"):
                current = technical
                continue
            if line.upper().startswith("HR"):
                current = hr
                continue
            cleaned = line.lstrip("0123456789.-) ").strip()
            if cleaned and current is not None:
                current.append(cleaned)

        if len(technical) >= 5 and len(hr) >= 3:
            return {"technical": technical[:10], "hr": hr[:5]}
        return None
    except Exception:
        return None


def generate_interview_questions(
    job_description: str,
    skills_found: List[str],
    use_openai: bool = False,
) -> dict:
    """
    Generate technical and HR interview questions tailored to the
    job description and skills detected.

    Args:
        job_description (str): The job description text.
        skills_found (List[str]): Skills identified in the job description.
        use_openai (bool, optional): Whether to attempt OpenAI-based
            generation if an API key is available. Defaults to False.

    Returns:
        dict: Dictionary with keys 'technical' (list of 10 questions)
            and 'hr' (list of 5 questions).
    """
    if use_openai:
        api_key = os.getenv("OPENAI_API_KEY", "")
        ai_result = _generate_with_openai(job_description, api_key)
        if ai_result:
            return ai_result

    technical_questions: List[str] = []

    for skill in skills_found:
        if skill in _SKILL_QUESTION_TEMPLATES:
            technical_questions.append(_SKILL_QUESTION_TEMPLATES[skill])
        if len(technical_questions) >= 10:
            break

    if len(technical_questions) < 10:
        remaining = 10 - len(technical_questions)
        technical_questions.extend(_GENERIC_TECHNICAL_QUESTIONS[:remaining])

    technical_questions = technical_questions[:10]
    while len(technical_questions) < 10:
        technical_questions.append(
            "Describe a time you had to learn a new tool or technology quickly for a project."
        )

    hr_questions = list(_HR_QUESTIONS)[:5]

    return {"technical": technical_questions, "hr": hr_questions}
