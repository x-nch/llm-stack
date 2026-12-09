import json
from typing import Any

ENHANCE_SYSTEM_PROMPT = (
    'Reply only with JSON in the shape {"positive": "...", "negative": "..."}.\n'
    'user: lighthouse\n'
    '{"positive": "a lonely lighthouse on jagged cliffs, storm clouds, dramatic side light, '
    '50mm photograph", "negative": "blurry, low quality, watermark"}\n'
    'user: woman in a garden\n'
    '{"positive": "young woman in a sunlit garden, candid portrait, soft natural light, '
    'shallow depth of field, 85mm lens", "negative": "deformed hands, extra fingers, cartoon"}'
)


def parse_enhancement(text: str, original: str) -> dict[str, Any]:
    """Extract {positive, negative} from model output; fall back to the original prompt."""
    fallback: dict[str, Any] = {"positive": original, "negative": ""}
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return fallback
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return fallback
    if not isinstance(data, dict):
        return fallback
    positive = data.get("positive")
    negative = data.get("negative")
    if not isinstance(positive, str) or not positive.strip():
        return fallback
    return {
        "positive": positive.strip(),
        "negative": negative.strip() if isinstance(negative, str) else "",
    }
