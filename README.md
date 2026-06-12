# AI Resume Analyzer & ATS Score Checker

A production-ready Streamlit web application that analyzes a resume (PDF)
against a job description and generates an ATS-style evaluation report,
including a match score, skills comparison, strengths/weaknesses analysis,
and interview preparation questions.

## Features

- **Resume Upload**: Upload a PDF resume and extract its full text content.
- **Job Description Input**: Paste any job description for comparison.
- **ATS Match Score**: TF-IDF + cosine similarity based score (0-100%).
- **Skills Extraction**: Detects 20+ common technical skills in both documents.
- **Resume Strength Analysis**: Strengths, weaknesses, missing keywords, and
  improvement suggestions.
- **Interview Preparation**: 10 technical + 5 HR interview questions, with
  optional OpenAI-powered generation.
- **Interactive Dashboard**: Plotly gauge chart for ATS score and bar chart
  for skills comparison.
- **Robust Error Handling**: Friendly messages for invalid PDFs, empty
  inputs, and missing data — the app never crashes.

## Project Structure

```
project/
│
├── app.py
├── requirements.txt
├── .env.example
├── utils/
│   ├── __init__.py
│   ├── pdf_parser.py
│   ├── skill_extractor.py
│   ├── ats_calculator.py
│   └── interview_generator.py
└── README.md
```

## Installation

1. **Clone or download** this project folder.

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **(Optional) Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and add your `OPENAI_API_KEY` if you want AI-generated
   interview questions. This is entirely optional — the app works fully
   without it using built-in question templates.

## Running the App

```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

## Usage

1. Go to **Home & Upload** in the sidebar.
2. Upload your resume as a PDF file.
3. Paste the target job description into the text area.
4. Click **Analyze Resume**.
5. Explore the results across the **Dashboard**, **Resume Insights**, and
   **Interview Prep** tabs in the sidebar.

## Notes on NLTK Data

On first run, the app may attempt to download the NLTK `stopwords` corpus
automatically. If your environment has no internet access, the app
automatically falls back to a built-in stopword list, so functionality is
preserved.

## Disclaimer

This tool provides automated, heuristic-based feedback for guidance
purposes only. It does not guarantee outcomes with any real-world
Applicant Tracking System or hiring process.
