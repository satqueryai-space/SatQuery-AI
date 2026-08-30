from typing import Dict


def route_query(
    query: str,
    image_ids: list[str] | None = None
) -> Dict:
    """
    Route SatQuery-AI queries to the appropriate analysis task.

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
        and any(
            keyword in query_lower
            for keyword in change_keywords
        )
    ):
        return {
            "agent": "analysis_agent",
            "task": "change_detection",
            "query": query,
            "reason": "Two images and a temporal/change query were provided."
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

    if (
        len(image_ids) > 0
        and any(
            keyword in query_lower
            for keyword in grounding_keywords
        )
    ):
        return {
            "agent": "analysis_agent",
            "task": "grounding",
            "query": query,
            "reason": "Query requests object localization."
        }


    # =========================================================
    # CAPTIONING
    # =========================================================

    caption_keywords = [
        "describe this image",
        "describe the image",
        "describe the scene",
        "give me a description",
        "caption this",
        "generate a caption",
        "what does this image show",
        "what is shown in this image"
    ]

    if (
        len(image_ids) > 0
        and any(
            keyword in query_lower
            for keyword in caption_keywords
        )
    ):
        return {
            "agent": "analysis_agent",
            "task": "captioning",
            "query": query,
            "reason": "Query requests image captioning."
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
        "present"
    ]

    if (
        len(image_ids) > 0
        and any(
            keyword in query_lower
            for keyword in vqa_keywords
        )
    ):
        return {
            "agent": "analysis_agent",
            "task": "vqa",
            "query": query,
            "reason": "Query requires visual question answering."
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
        "water",
        "vegetation",
        "forest",
        "lake",
        "river",
        "building",
        "road",
        "mountain",
        "snow",
        "cloud",
        "area",
        "coverage",
        "percentage",
        "percent",
        "dominant",
        "feature",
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
        "colour"
    ]

    if (
        len(image_ids) > 0
        and any(
            keyword in query_lower
            for keyword in image_keywords
        )
    ):
        return {
            "agent": "analysis_agent",
            "task": "image_analysis",
            "query": query,
            "reason": "Query requires satellite image analysis."
        }


    # =========================================================
    # GENERAL QUERY
    # =========================================================

    return {
        "agent": "general_agent",
        "task": "general",
        "query": query,
        "reason": "Query does not require image analysis."
    }