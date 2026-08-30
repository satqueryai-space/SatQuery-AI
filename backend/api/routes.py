from pathlib import Path
import shutil
import uuid

from fastapi import APIRouter, UploadFile, File, HTTPException

from api.schemas import AnalyzeRequest, AnalysisResponse

from agents.query_router import route_query
from agents.general_agent import answer_general_query
from agents.analysis_agent import analyze_query


router = APIRouter()


# =========================================================
# PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# HEALTH CHECK
# =========================================================

@router.get("/health")
async def health():
    return {
        "status": "ok",
        "message": "SatQuery-AI backend is running"
    }


# =========================================================
# IMAGE UPLOAD
# =========================================================

@router.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    """
    Upload a satellite image.

    Returns an image_id that can later be supplied
    to the /analyze endpoint.
    """

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename provided."
        )

    allowed_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".tif",
        ".tiff"
    }

    extension = Path(file.filename).suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format. "
                   "Allowed: JPG, JPEG, PNG, WEBP, TIF, TIFF."
        )

    # Generate a unique filename so uploads never overwrite
    # each other.
    original_name = Path(file.filename).name
    unique_name = f"{uuid.uuid4().hex}_{original_name}"

    file_path = UPLOAD_DIR / unique_name

    try:
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save image: {str(e)}"
        )

    return {
        "image_id": unique_name,
        "filename": original_name,
        "content_type": file.content_type,
        "size": file_path.stat().st_size
    }


# =========================================================
# ANALYZE QUERY
# =========================================================

@router.post("/analyze", response_model=AnalysisResponse)
async def analyze(request: AnalyzeRequest):
    """
    Main SatQuery-AI endpoint.

    Routes the user's query to either:

    1. Satellite image analysis
    2. General query agent
    """

    query = request.query.strip()
    image_ids = request.image_ids or []

    if not query:
        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty."
        )

    execution_trace = [
        "Query received"
    ]

    # =====================================================
    # STEP 1: ROUTE QUERY
    # =====================================================

    route_result = None

    try:
        route_result = route_query(
            query=query,
            image_ids=image_ids
        )

    except TypeError:
        # Backward compatibility if router only accepts query
        try:
            route_result = route_query(query)
        except Exception as e:
            execution_trace.append(
                f"Router fallback used: {str(e)}"
            )

    except Exception as e:
        execution_trace.append(
            f"Router error: {str(e)}"
        )

    # =====================================================
    # EXTRACT ROUTE NAME
    # =====================================================

    route_name = ""

    if isinstance(route_result, str):
        route_name = route_result.lower()

    elif isinstance(route_result, dict):
        route_name = str(
            route_result.get(
                "route",
                route_result.get(
                    "agent",
                    route_result.get(
                        "task",
                        route_result.get(
                            "intent",
                            ""
                        )
                    )
                )
            )
        ).lower()

    # =====================================================
    # STEP 2: DETERMINE IMAGE ANALYSIS
    # =====================================================

    query_lower = query.lower()

    image_keywords = {
        "image",
        "images",
        "satellite",
        "satellite image",
        "water",
        "lake",
        "river",
        "vegetation",
        "forest",
        "plant",
        "land",
        "ground",
        "built",
        "building",
        "urban",
        "brightness",
        "bright",
        "dark",
        "shadow",
        "rgb",
        "color",
        "colour",
        "dominant",
        "feature",
        "object",
        "area",
        "region",
        "terrain",
        "cloud",
        "road",
        "agriculture",
        "crop",
        "image analysis",
        "visual"
    }

    # Keywords specifically for temporal/change analysis
    change_keywords = {
        "change",
        "changes",
        "changed",
        "difference",
        "differences",
        "compare",
        "comparison",
        "before",
        "after",
        "previous",
        "current",
        "temporal",
        "time series",
        "growth",
        "increase",
        "decrease",
        "development",
        "deforestation",
        "construction",
        "land use change",
        "land cover change"
    }

    has_image_keywords = any(
        keyword in query_lower
        for keyword in image_keywords
    )

    has_change_keywords = any(
        keyword in query_lower
        for keyword in change_keywords
    )

    route_is_analysis = any(
        keyword in route_name
        for keyword in (
            "analysis",
            "analyze",
            "visual",
            "image",
            "satellite",
            "vqa",
            "grounding",
            "change",
            "detection"
        )
    )

    # Images are required for visual analysis.
    # Two or more images strongly indicate comparison/change detection.
    requires_image_analysis = (
        len(image_ids) > 0
        and (
            has_image_keywords
            or has_change_keywords
            or route_is_analysis
            or len(image_ids) >= 2
        )
    )

    # =====================================================
    # STEP 3: IMAGE ANALYSIS
    # =====================================================

    if requires_image_analysis:

        if len(image_ids) >= 2 and has_change_keywords:
            execution_trace.append(
                "Query identified as multi-image change analysis"
            )
        else:
            execution_trace.append(
                "Query routed to analysis_agent"
            )

        try:
            result = analyze_query(
                query=query,
                image_ids=image_ids
            )

            execution_trace.append(
                "Analysis agent processed query"
            )

        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Image analysis failed: {str(e)}"
            )

    # =====================================================
    # STEP 4: GENERAL QUERY
    # =====================================================

    else:

        execution_trace.append(
            "Query routed to general_agent"
        )

        try:
            result = answer_general_query(query)

            execution_trace.append(
                "General agent processed query"
            )

        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"General query processing failed: {str(e)}"
            )

    # =====================================================
    # STEP 5: NORMALIZE RESULT
    # =====================================================

    if isinstance(result, dict):

        answer = result.get(
            "answer",
            "No answer generated."
        )

        confidence = result.get(
            "confidence",
            0.5
        )

        task = result.get(
            "task",
            "completed"
        )

        evidence = result.get(
            "evidence",
            []
        )

        visual_output = result.get(
            "visual_output",
            None
        )

        statistics = result.get(
            "statistics",
            {}
        )

        agent_trace = result.get(
            "execution_trace",
            []
        )

        if agent_trace:
            execution_trace.extend(agent_trace)

    else:

        answer = str(result)
        confidence = 1.0
        task = "completed"
        evidence = []
        visual_output = None
        statistics = {}

    # =====================================================
    # STEP 6: FINAL RESPONSE
    # =====================================================

    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.5

    # Keep confidence in valid range
    confidence = max(0.0, min(1.0, confidence))

    return AnalysisResponse(
        answer=str(answer),
        confidence=confidence,
        task=str(task),
        evidence=evidence,
        visual_output=visual_output,
        statistics=statistics,
        execution_trace=execution_trace
    )