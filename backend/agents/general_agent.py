import os
from typing import Dict

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if api_key:
    client = OpenAI(api_key=api_key)
else:
    client = None


def answer_general_query(query: str) -> Dict:
    """
    Handle general non-image queries using OpenAI.
    """

    if client is None:
        return {
            "answer": "OPENAI_API_KEY is not configured.",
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
                "OPENAI_API_KEY not found"
            ]
        }

    try:
        response = client.responses.create(
            model="gpt-4.1-mini",
            input=query
        )

        answer = response.output_text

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
                "OpenAI API called",
                "General agent generated response"
            ]
        }

    except Exception as e:
        return {
            "answer": f"OpenAI API error: {str(e)}",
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
                "OpenAI API call failed"
            ]
        }