from langchain_openai import ChatOpenAI
from langchain_core.language_models import BaseChatModel
from config.settings import get_settings
from typing import Optional


_settings = get_settings()


def create_llm(
    provider: str = "lm_studio",
    model: Optional[str] = None,
    temperature: float = 0.1,
    max_tokens: int = 1024,
) -> BaseChatModel:
    if provider == "lm_studio":
        return ChatOpenAI(
            base_url=_settings.lm_studio_base_url,
            model=model or _settings.lm_studio_model,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key="not-needed",
        )

    elif provider == "openai":
        return ChatOpenAI(
            model=model or "gpt-4o",
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=_settings.openai_api_key,
        )

    elif provider == "groq":
        return ChatOpenAI(
            model=model or "llama-3.1-70b-versatile",
            temperature=temperature,
            max_tokens=max_tokens,
            base_url="https://api.groq.com/openai/v1",
            api_key=_settings.groq_api_key,
        )

    elif provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model or "gemini-1.5-pro",
            temperature=temperature,
            api_key=_settings.gemini_api_key,
        )

    else:
        raise ValueError(f"Unknown provider: {provider}")


_supervisor_llm: Optional[BaseChatModel] = None


def get_supervisor_llm() -> BaseChatModel:
    global _supervisor_llm
    if _supervisor_llm is None:
        _supervisor_llm = create_llm(provider="lm_studio", temperature=0.1)
    return _supervisor_llm


def get_tool_llm() -> BaseChatModel:
    return create_llm(provider="lm_studio", temperature=0.05, max_tokens=512)
