"""Multimodal VLM client wrapper supporting Google Gemini and Groq."""

import base64
import io
import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

from PIL import Image
from langchain_core.messages import HumanMessage, SystemMessage

from config import settings

logger = logging.getLogger(__name__)

# Pre-seed known text-only models so we skip wasted base64 uploads and 400 roundtrips
_UNSUPPORTED_VISION_MODELS: set[str] = {
    "groq:openai/gpt-oss-120b",
    "groq:openai/gpt-oss-20b",
    "groq:llama-3.3-70b-versatile",
    "groq:llama-3.1-8b-instant",
    "groq:llama3-70b-8192",
    "groq:llama3-8b-8192",
}


def _active_model_key() -> str:
    provider = settings.VLM_PROVIDER
    model = settings.GROQ_MODEL if provider == "groq" else settings.GEMINI_MODEL
    return f"{provider}:{model}"


def model_supports_vision() -> bool:
    """Return False if the active model has already rejected multimodal image inputs."""
    return _active_model_key() not in _UNSUPPORTED_VISION_MODELS


def encode_image_base64(image_path: str, max_dim: int = 1024) -> Optional[str]:
    """Read a local image, downscale if large for fast VLM upload, and return a base64 data URI."""
    path = Path(image_path)
    if not path.exists():
        return None
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            if max(img.size) > max_dim:
                img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=82, optimize=True)
            data = base64.b64encode(buf.getvalue()).decode("utf-8")
            return f"data:image/jpeg;base64,{data}"
    except Exception:
        suffix = path.suffix.lower().lstrip(".")
        mime = "image/png" if suffix == "png" else "image/jpeg"
        data = base64.b64encode(path.read_bytes()).decode("utf-8")
        return f"data:{mime};base64,{data}"


def get_vlm_client(temperature: float = 0.1):
    """Instantiate the configured LangChain chat/VLM model (Gemini or Groq)."""
    provider = settings.VLM_PROVIDER

    if provider == "groq":
        if not settings.GROQ_API_KEY or settings.GROQ_API_KEY.startswith("your_"):
            return None
        from langchain_groq import ChatGroq

        extra_kwargs: dict[str, Any] = {}
        model_lower = settings.GROQ_MODEL.lower()
        if model_lower.startswith("qwen/"):
            extra_kwargs["reasoning_effort"] = "none"
        elif model_lower.startswith("openai/gpt-oss"):
            extra_kwargs["reasoning_effort"] = "low"

        return ChatGroq(
            api_key=settings.GROQ_API_KEY,
            model=settings.GROQ_MODEL,
            temperature=temperature,
            timeout=30,
            max_retries=1,
            **extra_kwargs,
        )

    # Default to Gemini
    if not settings.GOOGLE_API_KEY or settings.GOOGLE_API_KEY.startswith("your_"):
        return None
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        google_api_key=settings.GOOGLE_API_KEY,
        model=settings.GEMINI_MODEL,
        temperature=temperature,
        timeout=30,
        max_retries=1,
    )


def build_multimodal_message(
    text_prompt: str,
    image_paths: Optional[list[str]] = None,
) -> HumanMessage:
    """Build a LangChain HumanMessage with text and optional base64 images."""
    image_blocks: list[dict[str, Any]] = []
    for img_path in image_paths or []:
        data_uri = encode_image_base64(img_path)
        if data_uri:
            image_blocks.append(
                {
                    "type": "image_url",
                    "image_url": {"url": data_uri},
                }
            )

    # Use plain string content when no images are attached (required by text-only models)
    if not image_blocks:
        return HumanMessage(content=text_prompt)

    content: list[dict[str, Any]] = [{"type": "text", "text": text_prompt}, *image_blocks]
    return HumanMessage(content=content)


def _extract_response_text(response: Any) -> str:
    content = response.content
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ).strip()
    return str(content).strip()


def invoke_vlm(
    system_prompt: str,
    user_prompt: str,
    image_paths: Optional[list[str]] = None,
    temperature: float = 0.1,
) -> Optional[str]:
    """Invoke the configured VLM with optional images, falling back to text-only if unsupported."""
    client = get_vlm_client(temperature=temperature)
    if client is None:
        return None

    effective_images = image_paths if model_supports_vision() else None
    human_msg = build_multimodal_message(user_prompt, image_paths=effective_images)
    messages = [SystemMessage(content=system_prompt), human_msg]

    try:
        return _extract_response_text(client.invoke(messages))
    except Exception as exc:
        err_str = str(exc).lower()
        # If the configured model is text-only (e.g., rejects multimodal list content), cache and retry text-only
        if isinstance(human_msg.content, list) and (
            "must be a string" in err_str
            or "image" in err_str
            or "multimodal" in err_str
            or "vision" in err_str
        ):
            _UNSUPPORTED_VISION_MODELS.add(_active_model_key())
            logger.warning(
                "Model %s rejected multimodal image input; caching as text-only and retrying.",
                _active_model_key(),
            )
            text_only_messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
            return _extract_response_text(client.invoke(text_only_messages))
        raise


def extract_json_block(raw_text: str) -> Optional[dict]:
    """Extract and parse a JSON object from an LLM response."""
    if not raw_text:
        return None
    # Try direct parse first
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        pass

    # Try fenced ```json ... ``` block
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass

    # Try first {...} span
    brace_match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    return None
