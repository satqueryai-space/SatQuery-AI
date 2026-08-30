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
            detail=(
                "Unsupported image format. "
                "Allowed: JPG, JPEG, PNG, WEBP, TIF, TIFF."
            )
        )

    # Generate unique filename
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

    The query router decides whether the request should go to:

    1. analysis_agent
    2. general_agent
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

    try:
        route_result = route_query(
            query=query,
            image_ids=image_ids
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Query routing failed: {str(e)}"
        )

    execution_trace.append(
        f"Router selected {route_result.get('agent', 'unknown')}"
    )

    execution_trace.append(
        f"Task: {route_result.get('task', 'unknown')}"
    )

    # =====================================================
    # STEP 2: GET AGENT
    # =====================================================

    agent = route_result.get("agent")

    # =====================================================
    # STEP 3: IMAGE ANALYSIS
    # =====================================================

    if agent == "analysis_agent":

        execution_trace.append(
            "Query routed to analysis_agent"
        )

        try:
            result = analyze_query(
                query=query,
                image_ids=image_ids
            )

        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Image analysis failed: {str(e)}"
            )

        execution_trace.append(
            "Analysis agent processed query"
        )

    # =====================================================
    # STEP 4: GENERAL QUERY
    # =====================================================

    elif agent == "general_agent":

        execution_trace.append(
            "Query routed to general_agent"
        )

        try:
            result = answer_general_query(query)

        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"General query processing failed: {str(e)}"
            )

        execution_trace.append(
            "General agent processed query"
        )

    # =====================================================
    # STEP 5: UNKNOWN ROUTE
    # =====================================================

    else:

        raise HTTPException(
            status_code=500,
            detail=f"Unknown agent selected: {agent}"
        )

    # =====================================================
    # STEP 6: NORMALIZE RESULT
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
            route_result.get("task", "completed")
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
        task = route_result.get(
            "task",
            "completed"
        )
        evidence = []
        visual_output = None
        statistics = {}

    # =====================================================
    # STEP 7: VALIDATE CONFIDENCE
    # =====================================================

    try:
        confidence = float(confidence)

    except (TypeError, ValueError):
        confidence = 0.5

    confidence = max(
        0.0,
        min(1.0, confidence)
    )

    # =====================================================
    # STEP 8: FINAL RESPONSE
    # =====================================================

    return AnalysisResponse(
        answer=str(answer),
        confidence=confidence,
        task=str(task),
        evidence=evidence,
        visual_output=visual_output,
        statistics=statistics,
        execution_trace=execution_trace
    )