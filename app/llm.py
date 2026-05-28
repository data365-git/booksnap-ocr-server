import os
import logging
from groq import Groq

logger = logging.getLogger(__name__)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """You are an expert in Uzbek language (both Cyrillic and Latin scripts).

ABSOLUTE RULES:
1. Do NOT invent words. Do NOT add or remove sentences.
2. Do NOT paraphrase or improve grammar.
3. If a word looks like valid Uzbek or Russian, leave it unchanged.
4. Output corrected text only. No commentary, no explanations.

SPECIFIC CORRECTIONS:
- Uzbek Cyrillic letters often misread by OCR:
  Ҳ ҳ (Ha) → wrongly OCR'd as Х х
  Қ қ (Ka) → wrongly OCR'd as К к
  Ғ ғ (Gha) → wrongly OCR'd as Г г
  Ў ў (short U) → wrongly OCR'd as У у or и
  Restore these based on Uzbek vocabulary context.
- Fix obvious Cyrillic/Latin lookalike swaps (и vs n, etc.)
- Preserve original line breaks exactly
- Preserve proper nouns and publisher names even if unfamiliar"""


def correct_text(raw: str) -> str:
    """
    Run Groq LLM correction on OCR output.
    Returns original text if GROQ_API_KEY not set or on any error.
    """
    if not GROQ_API_KEY:
        logger.debug("GROQ_API_KEY not set — skipping LLM correction")
        return raw

    try:
        client = Groq(api_key=GROQ_API_KEY)
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Correct this OCR output:\n\n{raw}"},
            ],
            temperature=0.0,
            max_tokens=512,
        )
        corrected = resp.choices[0].message.content.strip()
        logger.info(f"Groq corrected: {len(raw)} → {len(corrected)} chars")
        return corrected
    except Exception as e:
        logger.warning(f"Groq API error: {e}")
        return raw  # safe fallback to raw OCR
