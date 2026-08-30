from typing import Dict


def route_query(
    query: str,
    image_ids: list[str] | None = None
) -> Dict:
    """
    Route SatQuery-AI queries to the appropriate agent.

    Supported tasks:
    - change_detection
    - vqa
    - grounding
    - captioning
    - image_analysis
    - general
    """

    query_lower = query.lower().strip()
    image_ids = image_ids or []

    # =========================================================
    # NO IMAGE -> GENERAL AGENT
    # =========================================================

    if not image_ids:
        return {
            "agent": "general_agent",
            "task": "general",
            "query": query,
            "reason": "No images were supplied."
        }

    # =========================================================
    # CHANGE DETECTION
    # =========================================================

    change_keywords = [
        "change",
        "changes",
        "changed",
        "difference",
        "differences",
        "compare",
        "comparison",
        "before and after",
        "before vs after",
        "earlier and later",
        "earlier vs later",
        "previous and current",
        "over time",
        "temporal",
        "time series",
        "growth",
        "increase",
        "decrease",
        "development",
        "construction",
        "deforestation",
        "land use change",
        "land cover change",
        "what changed",
        "how has it changed",
        "what is different"
    ]

    if (
        len(image_ids) >= 2
        and any(keyword in query_lower for keyword in change_keywords)
    ):
        return {
            "agent": "analysis_agent",
            "task": "change_detection",
            "query": query,
            "reason": "Multiple images and a change/comparison query were provided."
        }

    # =========================================================
    # GROUNDING / LOCALIZATION
    # =========================================================

    grounding_keywords = [
        "where is",
        "where are",
        "locate",
        "location of",
        "find",
        "point out",
        "show me where",
        "mark",
        "bounding box",
        "bounding boxes",
        "coordinates",
        "identify the location"
    ]

    if any(keyword in query_lower for keyword in grounding_keywords):
        return {
            "agent": "analysis_agent",
            "task": "grounding",
            "query": query,
            "reason": "The query requests localization of objects or features."
        }

    # =========================================================
    # CAPTIONING
    # =========================================================

    caption_keywords = [
        "describe this image",
        "describe the image",
        "describe this satellite image",
        "describe the scene",
        "give me a description",
        "caption this",
        "generate a caption",
        "what does this image show",
        "what is shown in this image",
        "describe the land cover",
        "describe the area"
    ]

    if any(keyword in query_lower for keyword in caption_keywords):
        return {
            "agent": "analysis_agent",
            "task": "captioning",
            "query": query,
            "reason": "The query requests a description of the uploaded image."
        }

    # =========================================================
    # VQA
    # =========================================================

    vqa_keywords = [
        "how many",
        "is there",
        "are there",
        "what is",
        "what are",
        "which",
        "does the image",
        "can you identify",
        "identify",
        "count",
        "visible",
        "present",
        "objects",
        "object",
        "infrastructure",
        "major objects",
        "features"
    ]

    if any(keyword in query_lower for keyword in vqa_keywords):
        return {
            "agent": "analysis_agent",
            "task": "vqa",
            "query": query,
            "reason": "The query requires visual question answering."
        }

    # =========================================================
    # GENERAL IMAGE ANALYSIS
    # =========================================================

    image_keywords = [
        "image",
        "satellite",
        "picture",
        "photo",
        "visual",
        "scene",
        "shown",
        "visible",
        "land",
        "land cover",
        "water",
        "vegetation",
        "forest",
        "lake",
        "river",
        "building",
        "buildings",
        "road",
        "roads",
        "bridge",
        "bridges",
        "mountain",
        "snow",
        "cloud",
        "area",
        "coverage",
        "percentage",
        "percent",
        "dominant",
        "feature",
        "features",
        "detect",
        "detection",
        "classification",
        "analyze",
        "analysis",
        "pixel",
        "rgb",
        "red",
        "green",
        "blue",
        "bright",
        "brightness",
        "dark",
        "darkness",
        "color",
        "colour",
        "infrastructure"
    ]

    if any(keyword in query_lower for keyword in image_keywords):
        return {
            "agent": "analysis_agent",
            "task": "image_analysis",
            "query": query,
            "reason": "An uploaded image is available and the query requires visual analysis."
        }

    # =========================================================
    # IMPORTANT FALLBACK
    # =========================================================
    #
    # If an image was uploaded but the query doesn't contain
    # obvious keywords, still send it to the image agent.
    #
    # Example:
    # "Tell me about this"
    # "What do you see?"
    # "Explain this"
    #
    # =========================================================

    if image_ids:
        return {
            "agent": "analysis_agent",
            "task": "image_analysis",
            "query": query,
            "reason": "An image was uploaded, so the query is treated as image-related."
        }

    # =========================================================
    # GENERAL QUERY
    # =========================================================

    return {
        "agent": "general_agent",
        "task": "general",
        "query": query,
        "reason": "The query does not require image analysis."
    }