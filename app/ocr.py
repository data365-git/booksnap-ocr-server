import logging
import numpy as np
from PIL import Image
from typing import Tuple

logger = logging.getLogger(__name__)

# Singleton — initialized once at import time so Railway startup warms the model
_ocr = None

def _get_ocr():
    global _ocr
    if _ocr is None:
        logger.info("Initializing PaddleOCR (first call)...")
        from paddleocr import PaddleOCR
        _ocr = PaddleOCR(use_textline_orientation=True, lang="ru")
        logger.info("PaddleOCR ready.")
    return _ocr


def run_ocr(img: Image.Image) -> Tuple[str, float]:
    """
    Run PaddleOCR on a PIL Image.
    Returns (text, mean_confidence) where confidence is 0.0–1.0.
    """
    ocr = _get_ocr()
    arr = np.array(img)

    try:
        result = ocr.predict(input=arr)
    except Exception as e:
        logger.error(f"PaddleOCR predict failed: {e}")
        return "", 0.0

    if not result or not result[0]:
        return "", 0.0

    try:
        res_data = result[0].json.get("res", {})
        texts = res_data.get("rec_texts", [])
        scores = res_data.get("rec_scores", [])
    except (AttributeError, TypeError):
        # Fallback for older PaddleOCR result formats
        try:
            pages = result[0] if isinstance(result[0], list) else []
            texts = [line[1][0] for line in pages if line and len(line) > 1]
            scores = [line[1][1] for line in pages if line and len(line) > 1]
        except Exception:
            return "", 0.0

    if not texts:
        return "", 0.0

    text = "\n".join(t for t in texts if len(t.strip()) >= 2)
    mean_conf = float(np.mean(scores)) if scores else 0.0
    return text, mean_conf
