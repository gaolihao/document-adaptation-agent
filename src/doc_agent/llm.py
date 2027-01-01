from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

from doc_agent.config import get_settings
from doc_agent.demo import DemoLLM


def get_llm() -> BaseChatModel | DemoLLM:
    """Return the prepared demo, a server you run yourself, or Gemini, in that order."""
    settings = get_settings()
    if settings.demo_mode:
        return DemoLLM()
    if settings.model_url:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            base_url=settings.model_url,
            model=settings.model_name,
            api_key=settings.model_key or "none",
            timeout=1800,
            max_retries=1,
        )
    if not settings.api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY (or GEMINI_API_KEY) is not set. "
            "Copy .env.example to .env and add your Gemini API key from "
            "https://aistudio.google.com/apikey"
        )

    kwargs: dict = {
        "model": settings.gemini_model,
        "google_api_key": settings.api_key,
    }

    thinking = settings.gemini_thinking_level.strip().lower()
    if thinking:
        # Alias for reasoning_effort on Gemini 3+
        kwargs["thinking_level"] = thinking

    return ChatGoogleGenerativeAI(**kwargs)
