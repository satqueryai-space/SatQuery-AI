from backend.models.vqa.geochat_vqa import GeoChatVQA


# Load the model only once when the service starts
vqa_model = GeoChatVQA()


def ask_vqa(image_path: str, question: str) -> str:
    """
    Send an image and question to GeoChat VQA.
    """
    return vqa_model.answer(
        image_path=image_path,
        question=question,
    )