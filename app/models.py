from pydantic import BaseModel
from typing import Optional

class OcrResponse(BaseModel):
    text: str
    confidence: float          # 0.0–1.0, from PaddleOCR
    corrected: bool            # True if Groq LLM correction ran
    engine: str = "paddleocr" # always "paddleocr" for now
    error: Optional[str] = None
