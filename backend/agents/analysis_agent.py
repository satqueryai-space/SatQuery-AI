import os
from pathlib import Path
from typing import Dict

import rasterio
from dotenv import load_dotenv
from openai import OpenAI

# Add parent project directory to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[2]

import sys

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from member2_remote_sensing.customer_pipeline import run_pipeline


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if api_key:
    client = OpenAI(api_key=api_key)
else:
    client = None


# ============================================================
# PATHS
# ============================================================

BACKEND_DIR = Path(__file__).resolve().parents[1]
UPLOAD_DIR = BACKEND_DIR / "uploads"


# ============================================================
# ANALYSIS AGENT
# ============================================================

def analyze_query(query: str, image_ids: list[str]) -> Dict:

    if not image_ids:
        return {
            "answer": "Please upload satellite images before asking an image-analysis question.",
            "confidence": 0.0,
            "task": "failed",
            "evidence": [],
            "visual_output": None,
            "statistics": {},
            "execution_trace": [
                "Analysis agent started",
                "No images supplied"
            ]
        }

    if len(image_ids) < 2:
        return {
            "answer": "Please upload two satellite images: an earlier image and a later image.",
            "confidence": 0.0,
            "task": "failed",
            "evidence": [],
            "visual_output": None,
            "statistics": {},
            "execution_trace": [
                "Analysis agent started",
                "Only one image supplied"
            ]
        }

    # --------------------------------------------------------
    # GET IMAGE PATHS
    # --------------------------------------------------------

    earlier_path = UPLOAD_DIR / Path(image_ids[0]).name
    later_path = UPLOAD_DIR / Path(image_ids[1]).name

    if not earlier_path.exists():
        return {
            "answer": f"Earlier image not found: {image_ids[0]}",
            "confidence": 0.0,
            "task": "failed",
            "evidence": [],
            "visual_output": None,
            "statistics": {},
            "execution_trace": [
                "Analysis agent started",
                "Earlier image not found"
            ]
        }

    if not later_path.exists():
        return {
            "answer": f"Later image not found: {image_ids[1]}",
            "confidence": 0.0,
            "task": "failed",
            "evidence": [],
            "visual_output": None,
            "statistics": {},
            "execution_trace": [
                "Analysis agent started",
                "Later image not found"
            ]
        }

    # --------------------------------------------------------
    # READ IMAGE INFORMATION
    # --------------------------------------------------------

    try:

        with rasterio.open(earlier_path) as src:
            earlier_info = {
                "width": src.width,
                "height": src.height,
                "bands": src.count,
                "crs": str(src.crs),
                "dtype": str(src.dtypes[0]),
            }

        with rasterio.open(later_path) as src:
            later_info = {
                "width": src.width,
                "height": src.height,
                "bands": src.count,
                "crs": str(src.crs),
                "dtype": str(src.dtypes[0]),
            }

    except Exception as e:

        return {
            "answer": f"Unable to read satellite images: {str(e)}",
            "confidence": 0.0,
            "task": "failed",
            "evidence": [],
            "visual_output": None,
            "statistics": {},
            "execution_trace": [
                "Analysis agent started",
                "Rasterio failed to read images"
            ]
        }

    # --------------------------------------------------------
    # RUN MEMBER 2 PIPELINE
    # --------------------------------------------------------

    try:

        with open(earlier_path, "rb") as earlier_file, \
             open(later_path, "rb") as later_file:

            pipeline_result = run_pipeline(
                earlier_file.read(),
                later_file.read()
            )

    except Exception as e:

        return {
            "answer": f"Remote sensing pipeline failed: {str(e)}",
            "confidence": 0.0,
            "task": "failed",
            "evidence": [],
            "visual_output": None,
            "statistics": {},
            "execution_trace": [
                "Analysis agent started",
                "Member 2 pipeline called",
                "Pipeline failed"
            ]
        }

    # --------------------------------------------------------
    # BUILD STATISTICS
    # --------------------------------------------------------

    statistics = {
        "earlier_image": earlier_info,
        "later_image": later_info,
        "pipeline_status": pipeline_result.get(
            "status",
            "unknown"
        )
    }

    # --------------------------------------------------------
    # GENERATE ANSWER
    # --------------------------------------------------------

    if client is None:

        answer = (
            "The satellite images were successfully received and "
            "validated. The remote-sensing pipeline is ready for "
            "analysis, but OPENAI_API_KEY is not configured."
        )

        return {
            "answer": answer,
            "confidence": 0.8,
            "task": "image_analysis",
            "evidence": [
                "Earlier satellite image validated",
                "Later satellite image validated"
            ],
            "visual_output": None,
            "statistics": statistics,
            "execution_trace": [
                "Analysis agent started",
                "Images loaded",
                "Member 2 pipeline executed",
                "OpenAI API key not configured"
            ]
        }

    # --------------------------------------------------------
    # ASK OPENAI TO EXPLAIN RESULT
    # --------------------------------------------------------

    try:

        prompt = f"""
You are SatQuery AI, a satellite image analysis assistant.

User query:
{query}

Two satellite images were processed.

Earlier image:
{earlier_info}

Later image:
{later_info}

Pipeline result:
{pipeline_result}

Give a concise answer to the user's query.

Important:
- Do not invent satellite observations.
- Only make claims supported by the supplied information.
- If the available pipeline result is insufficient to answer the
  user's question, clearly say that deeper remote-sensing analysis
  is required.
"""

        response = client.responses.create(
            model="gpt-4.1-mini",
            input=prompt
        )

        answer = response.output_text

        return {
            "answer": answer,
            "confidence": 0.85,
            "task": "image_analysis",
            "evidence": [
                "Satellite images validated",
                "Remote sensing pipeline executed"
            ],
            "visual_output": None,
            "statistics": statistics,
            "execution_trace": [
                "Analysis agent started",
                "Images loaded",
                "Member 2 pipeline executed",
                "OpenAI API called",
                "Analysis response generated"
            ]
        }

    except Exception as e:

        return {
            "answer": f"OpenAI analysis error: {str(e)}",
            "confidence": 0.0,
            "task": "failed",
            "evidence": [],
            "visual_output": None,
            "statistics": statistics,
            "execution_trace": [
                "Analysis agent started",
                "Images processed",
                "OpenAI API call failed"
            ]
        }