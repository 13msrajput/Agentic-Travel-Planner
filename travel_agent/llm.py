"""Build a LangChain chat model for the provider the user picked.

Provider packages are imported lazily, so you only need to install the one you
use. Every failure here is raised as LLMConfigurationError with a message that
says what to do about it.
"""

from __future__ import annotations

import os
import re
from typing import Optional

from . import config
from .exceptions import LLMConfigurationError

AGENT_RETRIES = 2


def get_api_key(provider: str, supplied: Optional[str] = None) -> str:
    """The key typed into the app if there is one, otherwise the one from the environment."""
    info = config.PROVIDERS[provider]
    return (supplied or os.getenv(info.env_key) or "").strip()


def provider_has_key(provider: str) -> bool:
    return bool(get_api_key(provider))


def create_chat_model(
    provider: str,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    fast: bool = False,
):
    """Return a chat model for `provider`. Raises LLMConfigurationError if it cannot be built.

    With fast=True the client never sleeps on retries and gives up after 30 seconds, so a throttled
    provider makes the planner fall back immediately instead of making the traveller wait.
    """
    if provider not in config.PROVIDERS:
        raise LLMConfigurationError(
            f"Unknown provider '{provider}'. Choose one of: "
            f"{', '.join(config.PROVIDERS)}."
        )
    info = config.PROVIDERS[provider]
    key = get_api_key(provider, api_key)
    if not key:
        raise LLMConfigurationError(
            f"No API key for {info.label}. Enter one in the sidebar or set {info.env_key} in your .env file."
        )
    model_name = (model or config.default_model_for(provider)).strip()
    timeout = config.FAST_MODEL_TIMEOUT if fast else config.AGENT_MODEL_TIMEOUT
    retries = 0 if fast else AGENT_RETRIES

    try:
        if provider == "openai":
            from langchain_openai import ChatOpenAI

            # Planning does not need long hidden reasoning, and "low" is much faster on gpt-5 models.
            extra = (
                {"reasoning_effort": "low"}
                if re.match(r"gpt-5(?!.*chat)", model_name)
                else {}
            )
            return ChatOpenAI(
                model=model_name,
                api_key=key,
                timeout=timeout,
                max_retries=retries,
                **extra,
            )
        if provider == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=key,
                timeout=timeout,
                max_retries=retries,
            )
        if provider == "groq":
            from langchain_groq import ChatGroq

            extra = {"reasoning_effort": "low"} if "gpt-oss" in model_name else {}
            return ChatGroq(
                model=model_name,
                api_key=key,
                timeout=timeout,
                max_retries=retries,
                **extra,
            )
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model_name, api_key=key, timeout=timeout, max_retries=retries
        )
    except ImportError as exc:
        raise LLMConfigurationError(
            f"The {info.label} integration is not installed. Run: pip install {info.package}"
        ) from exc
    except (
        Exception
    ) as exc:  # noqa: BLE001 - provider constructors raise assorted validation errors
        raise LLMConfigurationError(
            f"Could not set up {info.label} ({model_name}): {exc}"
        ) from exc
