from langchain_anthropic import ChatAnthropic
from backend.llm.custom_mistral import ChatMistral
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
import os
import google.auth.transport.requests
import requests


# Request settings per model. Default: temperature=0. Exceptions below were determined with
# scripts/test_llms.py; a value of None removes the parameter from the request.
DEFAULT_MODEL_SETTINGS = {"temperature": 0}
MODEL_SETTINGS = {
    # OpenAI: temperature=0 is rejected without reasoning_effort="none" (only the default 1 is
    # accepted); "minimal" is not a supported reasoning_effort for these models.
    "gpt-6-luna": {"reasoning_effort": "none"},
    "gpt-6-sol": {"reasoning_effort": "none"},
    # Anthropic: `temperature` is deprecated for these models; turn thinking off instead.
    "claude-haiku-5-5": {"temperature": None, "thinking": {"type": "disabled"}},
    "claude-sonnet-5-5": {"temperature": None, "thinking": {"type": "between_tools"}},
}


def get_model_settings(model: str) -> dict:
    """Request parameters for `model` (defaults merged with its exceptions, None dropped)."""
    settings = {**DEFAULT_MODEL_SETTINGS, **MODEL_SETTINGS.get(model, {})}
    return {k: v for k, v in settings.items() if v is not None}


def list_supported_models(provider=None):
    if provider == "OpenAI":
        return ["gpt-6-luna", "gpt-6-sol"]
    elif provider == "Anthropic":
        return ["claude-haiku-5-5", "claude-sonnet-5-5"]
    elif provider == "Gemini":
        return ["gemini-3.5-flash-lite", "gemini-3.6-flash"]
    elif provider == "Mistral":
        return ["mistral-small", "mistral-medium"]
    else:
        # Default fallback: all models grouped by provider
        return {
            "OpenAI": ["gpt-6-luna", "gpt-6-sol"],
            "Anthropic": ["claude-haiku-5-5", "claude-sonnet-5-5"],
            "Gemini": ["gemini-3.5-flash-lite", "gemini-3.6-flash"],
            "Mistral": ["mistral-small", "mistral-medium"]
        }


def get_llm(provider: str, model: str, api_key: str = None):
    settings = get_model_settings(model)
    if provider == "OpenAI":
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("Missing OpenAI API key.")
        return ChatOpenAI(model_name=model, openai_api_key=api_key, **settings)

    elif provider == "Anthropic":
        api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("Missing Anthropic API key.")
        return ChatAnthropic(model=model, anthropic_api_key=api_key, **settings)

    elif provider == "Gemini":
        api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Missing Gemini API key.")
        # --- Patch: Set proxy if available ---
        if "HTTP_PROXY" in os.environ or "http_proxy" in os.environ:

            proxies = {
                "http": os.getenv("http_proxy") or os.getenv("HTTP_PROXY"),
                "https": os.getenv("https_proxy") or os.getenv("HTTPS_PROXY")
            }

            google.auth.transport.requests.requests.Request = lambda *args, **kwargs: requests.Request(
                *args, **kwargs, proxies=proxies
            )

        return ChatGoogleGenerativeAI(model=model, google_api_key=api_key, **settings)


    elif provider == "Mistral":
        api_key = api_key or os.getenv("MISTRAL_API_KEY")
        if not api_key:
            raise ValueError("Missing Mistral API key.")
        return ChatMistral(model=model, mistral_api_key=api_key, **settings)

    else:
        raise ValueError(f"Unsupported provider: {provider}")

