"""
pdf_parser.py
Utility functions for extracting text from uploaded PDF resumes.
"""

from typing import Optional
import io

try:
    import PyPDF2
except ImportError:  # pragma: no cover
    PyPDF2 = None


class PDFParseError(Exception):
    """Custom exception raised when a PDF cannot be parsed."""
    pass


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract all text content from a PDF file given as bytes.

    Args:
        file_bytes (bytes): Raw bytes of the uploaded PDF file.

    Returns:
        str: Extracted text content from the PDF, stripped of
             leading/trailing whitespace.

    Raises:
        PDFParseError: If PyPDF2 is not installed, the file is not a
            valid PDF, or no extractable text is found.
    """
    if PyPDF2 is None:
        raise PDFParseError(
            "PyPDF2 is not installed. Please run 'pip install PyPDF2' "
            "and restart the application."
        )

    if not file_bytes:
        raise PDFParseError("The uploaded file is empty. Please upload a valid PDF resume.")

    try:
        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise PDFParseError(
            "The uploaded file could not be read as a PDF. "
            "Please ensure it is a valid, non-corrupted PDF file."
        ) from exc

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise PDFParseError(
                "The uploaded PDF is password protected and cannot be processed."
            ) from exc

    extracted_pages = []
    for page in reader.pages:
        try:
            page_text = page.extract_text() or ""
        except Exception:
            page_text = ""
        extracted_pages.append(page_text)

    full_text = "\n".join(extracted_pages).strip()

    if not full_text:
        raise PDFParseError(
            "No readable text could be extracted from this PDF. "
            "It may be a scanned/image-based resume. Please upload a "
            "text-based PDF resume."
        )

    return full_text


def clean_text(text: str) -> str:
    """
    Perform basic cleanup of extracted text (collapse whitespace).

    Args:
        text (str): Raw text extracted from a PDF.

    Returns:
        str: Cleaned text with normalized whitespace.
    """
    if not text:
        return ""
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines)
