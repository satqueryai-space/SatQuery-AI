import os
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv
from google import genai

BACKEND_DIR = Path(__file__).resolve().parents[1]

load_dotenv(BACKEND_DIR / ".env")

api_key = os.getenv("GEMINI_API_KEY")

if api_key:
    client = genai.Client(api_key=api_key)
else:
    client = None


def answer_general_query(query: str) -> Dict:
    """
    Handle general non-image queries using Google Gemini.
    """

    if client is None:
        return {
            "answer": "GEMINI_API_KEY is not configured.",
            "confidence": 0.0,
            "task": "failed",
            "evidence": [],
            "visual_output": None,
            "statistics": {
                "llm_used": False
            },
            "execution_trace": [
                "Query received",
                "Query routed to general_agent",
                "GEMINI_API_KEY not found"
            ]
        }

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=query
        )

        answer = response.text

        return {
            "answer": answer,
            "confidence": 1.0,
            "task": "completed",
            "evidence": [],
            "visual_output": None,
            "statistics": {
                "llm_used": True
            },
            "execution_trace": [
                "Query received",
                "Query routed to general_agent",
                "Gemini API called",
                "General agent generated response"
            ]
        }

    except Exception as e:
        return {
            "answer": f"Gemini API error: {str(e)}",
            "confidence": 0.0,
            "task": "failed",
            "evidence": [],
            "visual_output": None,
            "statistics": {
                "llm_used": False
            },
            "execution_trace": [
                "Query received",
                "Query routed to general_agent",
                "Gemini API call failed"
            ]
        }