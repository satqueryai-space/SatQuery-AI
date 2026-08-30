from fastapi import APIRouter, UploadFile, File, Form
import tempfile
import os

from backend.services.vqa_service import ask_vqa


router = APIRouter()


@router.post("/vqa")
async def vqa(
    question: str = Form(...),
    image: UploadFile = File(...),
):
    """
    Receive an image + question and return GeoChat's answer.
    """

    suffix = os.path.splitext(image.filename)[1]

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=suffix,
    ) as temp_file:

        contents = await image.read()
        temp_file.write(contents)
        temp_path = temp_file.name

    try:

        answer = ask_vqa(
            image_path=temp_path,
            question=question,
        )

        return {
            "question": question,
            "answer": answer,
        }

    finally:

        if os.path.exists(temp_path):
            os.remove(temp_path)