import io
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, Depends
from PIL import Image

from .auth import verify_token
from .models import OcrResponse
from .ocr import run_ocr, _get_ocr
from .llm import correct_text

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-warm PaddleOCR on startup (models already cached from Docker build)
    logger.info("Pre-warming PaddleOCR...")
    _get_ocr()
    logger.info("PaddleOCR ready — server accepting requests.")
    yield


app = FastAPI(title="BookSnap OCR Server", version="1.0.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/ocr", response_model=OcrResponse, dependencies=[Depends(verify_token)])
async def ocr_endpoint(file: UploadFile = File(...)) -> OcrResponse:
    """
    Accept a JPEG/PNG image, run PaddleOCR, optionally run Groq correction.
    Returns extracted text + confidence.
    """
    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        logger.error(f"Image decode error: {e}")
        return OcrResponse(text="", confidence=0.0, corrected=False, error=str(e))

    # Layer 1: PaddleOCR
    raw_text, confidence = run_ocr(img)
    logger.info(f"PaddleOCR: conf={confidence:.2f}, chars={len(raw_text)}")

    # Layer 2: Groq LLM correction (only if confidence < 0.90 or text is non-empty)
    corrected = False
    final_text = raw_text
    if raw_text.strip():
        try:
            final_text = correct_text(raw_text)
            corrected = final_text != raw_text
        except Exception as e:
            logger.warning(f"Groq correction skipped: {e}")
            final_text = raw_text

    return OcrResponse(text=final_text, confidence=confidence, corrected=corrected)
