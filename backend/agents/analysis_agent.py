import os
import sys
import mimetypes
from pathlib import Path
from typing import Dict

import rasterio
from dotenv import load_dotenv
from google import genai
from google.genai import types


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from member2_remote_sensing.customer_pipeline import run_pipeline


# ============================================================
# ENVIRONMENT
# ============================================================

BACKEND_DIR = Path(__file__).resolve().parents[1]

load_dotenv(BACKEND_DIR / ".env")

api_key = os.getenv("GEMINI_API_KEY")

if api_key:
    client = genai.Client(api_key=api_key)
else:
    client = None


# ============================================================
# PATHS
# ============================================================

UPLOAD_DIR = BACKEND_DIR / "uploads"


# ============================================================
# HELPERS
# ============================================================

def get_mime_type(path: Path) -> str:
    """
    Get MIME type for Gemini image input.
    """

    mime_type, _ = mimetypes.guess_type(str(path))

    if mime_type:
        return mime_type

    # Safe fallback
    return "image/png"


def get_image_info(path: Path) -> Dict:
    """
    Read basic satellite image metadata using rasterio.
    """

    with rasterio.open(path) as src:
        return {
            "width": src.width,
            "height": src.height,
            "bands": src.count,
            "crs": str(src.crs),
            "dtype": str(src.dtypes[0]),
        }


# ============================================================
# ANALYSIS AGENT
# ============================================================

def analyze_query(query: str, image_ids: list[str]) -> Dict:

    trace = [
        "Analysis agent started",
        "Query received"
    ]

    # --------------------------------------------------------
    # CHECK IMAGES
    # --------------------------------------------------------

    if not image_ids:

        return {
            "answer": "Please upload a satellite image before asking an image-analysis question.",
            "confidence": 0.0,
            "task": "failed",
            "evidence": [],
            "visual_output": None,
            "statistics": {},
            "execution_trace": trace + [
                "No images supplied"
            ]
        }

    trace.append(f"{len(image_ids)} image(s) supplied")

    # --------------------------------------------------------
    # GET IMAGE PATHS
    # --------------------------------------------------------

    image_paths = []

    for image_id in image_ids:

        image_path = UPLOAD_DIR / Path(image_id).name

        if not image_path.exists():

            return {
                "answer": f"Image not found: {image_id}",
                "confidence": 0.0,
                "task": "failed",
                "evidence": [],
                "visual_output": None,
                "statistics": {},
                "execution_trace": trace + [
                    f"Image not found: {image_id}"
                ]
            }

        image_paths.append(image_path)

    trace.append("All image files located")

    # --------------------------------------------------------
    # READ IMAGE INFORMATION
    # --------------------------------------------------------

    image_infos = []

    try:

        for image_path in image_paths:

            info = get_image_info(image_path)

            image_infos.append({
                "filename": image_path.name,
                **info
            })

    except Exception as e:

        return {
            "answer": f"Unable to read satellite image: {str(e)}",
            "confidence": 0.0,
            "task": "failed",
            "evidence": [],
            "visual_output": None,
            "statistics": {},
            "execution_trace": trace + [
                "Rasterio failed to read image"
            ]
        }

    trace.append("Satellite image metadata read")

    # --------------------------------------------------------
    # RUN MEMBER 2 PIPELINE
    # --------------------------------------------------------

    pipeline_result = {}

    if len(image_paths) >= 2:

        try:

            with open(image_paths[0], "rb") as earlier_file:
                earlier_bytes = earlier_file.read()

            with open(image_paths[1], "rb") as later_file:
                later_bytes = later_file.read()

            pipeline_result = run_pipeline(
                earlier_bytes,
                later_bytes
            )

            trace.append("Member 2 remote-sensing pipeline executed")

        except Exception as e:

            pipeline_result = {
                "status": "failed",
                "error": str(e)
            }

            trace.append("Member 2 pipeline failed")

    else:

        pipeline_result = {
            "status": "skipped",
            "reason": "Only one image supplied; single-image visual analysis requested."
        }

        trace.append(
            "Member 2 pipeline skipped because only one image was supplied"
        )

    # --------------------------------------------------------
    # CHECK GEMINI API KEY
    # --------------------------------------------------------

    if client is None:

        return {
            "answer": (
                "Satellite image received successfully, but "
                "GEMINI_API_KEY is not configured."
            ),
            "confidence": 0.0,
            "task": "failed",
            "evidence": [
                "Satellite image located",
                "Image metadata read"
            ],
            "visual_output": None,
            "statistics": {
                "images": image_infos,
                "pipeline": pipeline_result
            },
            "execution_trace": trace + [
                "GEMINI_API_KEY not configured"
            ]
        }

    # --------------------------------------------------------
    # PREPARE GEMINI INPUT
    # --------------------------------------------------------

    contents = []

    # Add actual satellite images
    for index, image_path in enumerate(image_paths):

        with open(image_path, "rb") as f:
            image_bytes = f.read()

        mime_type = get_mime_type(image_path)

        contents.append(
            types.Part.from_bytes(
                data=image_bytes,
                mime_type=mime_type
            )
        )

        if len(image_paths) == 1:
            contents.append(
                "This is the satellite image provided by the user."
            )

        elif index == 0:
            contents.append(
                "This is the EARLIER satellite image."
            )

        elif index == 1:
            contents.append(
                "This is the LATER satellite image."
            )

    # --------------------------------------------------------
    # PROMPT
    # --------------------------------------------------------

    prompt = f"""
You are SatQuery AI, a satellite and remote-sensing image analysis assistant.

The user asked:

"{query}"

You have been given the actual satellite image(s).

IMPORTANT RULES:

1. Analyze the actual pixels in the supplied image(s).
2. Do NOT invent objects that are not visibly supported by the image.
3. Do NOT assume that an object exists just because it is common in satellite imagery.
4. If the user asks about cars, bridges, roads, buildings, rivers,
   vegetation, construction, land cover, etc., inspect the image carefully.
5. If an object is too small or unclear to confidently identify, say so.
6. If two images are supplied, compare the EARLIER and LATER images.
7. Clearly distinguish observations from assumptions.
8. For satellite imagery, prefer phrases such as:
   "visible", "appears to be", "likely", or "cannot be confirmed"
   when appropriate.
9. Answer the user's exact question rather than giving a generic image caption.

Remote-sensing pipeline information:

{pipeline_result}

Image metadata:

{image_infos}

Now answer the user's question based primarily on the actual supplied image(s).
"""

    contents.append(prompt)

    trace.append("Actual satellite image(s) attached to Gemini request")

    # --------------------------------------------------------
    # CALL GEMINI
    # --------------------------------------------------------

    try:

        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=contents
        )

        answer = response.text

        if not answer:
            answer = "Gemini returned an empty response."

        trace.append("Gemini visual analysis completed")

        return {
            "answer": answer,
            "confidence": 0.9,
            "task": "image_analysis",
            "evidence": [
                "Actual satellite image supplied to Gemini",
                "Image metadata inspected",
                "Gemini visual analysis completed"
            ],
            "visual_output": None,
            "statistics": {
                "images": image_infos,
                "image_count": len(image_paths),
                "pipeline": pipeline_result,
                "llm_used": True
            },
            "execution_trace": trace
        }

    except Exception as e:

        return {
            "answer": f"Gemini visual analysis error: {str(e)}",
            "confidence": 0.0,
            "task": "failed",
            "evidence": [],
            "visual_output": None,
            "statistics": {
                "images": image_infos,
                "pipeline": pipeline_result,
                "llm_used": False
            },
            "execution_trace": trace + [
                "Gemini API call failed"
            ]
        }