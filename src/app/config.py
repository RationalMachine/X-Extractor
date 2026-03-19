"""Configuration management for X Reference Extractor.

Uses pydantic-settings for environment-driven configuration with
sensible defaults. Hard caps are enforced to control costs.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with environment variable support.

    All settings can be overridden via environment variables.
    List fields support comma-separated string values from env.

    Hard caps exist to prevent runaway costs:
    - max_thread_depth: Prevents infinite recursion on viral threads
    - max_quoted_expansions_per_run: Quoted tweets need separate API calls
    - max_media_ocr_per_run: Vision API calls are expensive
    - max_llm_fallbacks_per_run: LLM calls are most expensive

    Attributes:
        x_api_bearer_token: X API v2 bearer token
        max_latest_tweets: Max tweets to fetch per run
        max_thread_depth: Max depth for thread expansion (anti-recursion)
        max_quoted_expansions_per_run: Quoted tweet fetch limit (cost control)
        max_media_ocr_per_run: OCR operation cap (cost control)
        max_llm_fallbacks_per_run: LLM call limit (cost control)
        cue_words: Words indicating potential references
        allowed_link_domains: Trusted source domains for filtering
        log_level: Logging verbosity
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # Allow extra env vars without errors
        env_parse_enums=False,  # Don't try to parse strings as enums
    )

    # X API Configuration
    x_api_bearer_token: str | None = Field(
        default=None, description="X API v2 bearer token"
    )
    x_api_base_url: str = Field(
        default="https://api.x.com/2",
        description="X API v2 base URL",
    )
    http_timeout_seconds: int = Field(
        default=30,
        ge=1,
        description="HTTP request timeout in seconds",
    )

    # Fetch Limits - Hard caps for cost control
    max_latest_tweets: int = Field(
        default=150,
        ge=1,
        description="Maximum tweets to fetch per run. Default 150 balances coverage with API rate limits.",
    )
    max_thread_depth: int = Field(
        default=6,
        ge=0,
        description="Maximum depth for thread expansion. Prevents infinite recursion on viral threads.",
    )
    max_quoted_expansions_per_run: int = Field(
        default=25,
        ge=0,
        description="Maximum quoted tweets to expand per run. Each requires a separate API call.",
    )

    # Processing Limits - Hard caps for expensive operations
    max_media_ocr_per_run: int = Field(
        default=50,
        ge=0,
        description="Maximum OCR operations per run. Vision API calls are expensive; only high-confidence candidates.",
    )
    max_llm_fallbacks_per_run: int = Field(
        default=15,
        ge=0,
        description="Maximum LLM calls per run. Most expensive operation; reserved for high-value candidates.",
    )

    # Candidate Filtering
    candidate_score_threshold: float = Field(
        default=2.0,
        ge=0,
        description="Minimum score for a thread to be considered a candidate. Lower = more permissive. Default 2.0 for accounts with reply-heavy content.",
    )

    # Content Filtering
    cue_words: str | list[str] = Field(
        default="book,reading,chapter,author,article,essay,paper,source,recommend,link,excerpt,bibliography,history,report,study,research,document,legal,analysis,review,summary,notes,thread",
        description="Words indicating potential reference content (comma-separated string or list)",
    )
    allowed_link_domains: str | list[str] = Field(
        default="jstor.org,academia.edu,doi.org,archive.org,books.google.com,amazon.com,press.uchicago.edu,cambridge.org,oxfordacademic.com",
        description="Trusted domains for external link filtering (comma-separated string or list)",
    )

    # Mistral OCR Configuration
    mistral_api_key: str | None = Field(
        default=None,
        description="Mistral API key for OCR operations"
    )
    mistral_ocr_model: str = Field(
        default="mistral-ocr-latest",
        description="Mistral OCR model name"
    )
    mistral_api_base_url: str = Field(
        default="https://api.mistral.ai/v1",
        description="Mistral API base URL"
    )

    # Logging
    log_level: str = Field(
        default="INFO",
        pattern=r"^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$",
        description="Logging level",
    )

    @field_validator("cue_words", "allowed_link_domains", mode="before")
    @classmethod
    def parse_comma_separated(cls, v: Any) -> list[str]:
        """Parse comma-separated string into list.

        Environment variables often come as comma-separated strings.
        This validator handles the conversion.

        Args:
            v: Input value (list or comma-separated string)

        Returns:
            List of trimmed strings
        """
        if isinstance(v, str):
            return [item.strip() for item in v.split(",") if item.strip()]
        if isinstance(v, list):
            return [str(item).strip() for item in v if str(item).strip()]
        return v

    def masked_dict(self) -> dict[str, Any]:
        """Return settings as dict with secrets masked.

        Use this for logging or CLI output to avoid leaking tokens.

        Returns:
            Settings dict with sensitive values redacted.
        """
        result = {}
        for key, value in self.model_dump().items():
            if key in ("x_api_bearer_token", "mistral_api_key") and value:
                # Show only first 4 and last 4 chars of token
                token = str(value)
                if len(token) > 12:
                    result[key] = f"{token[:4]}...{token[-4:]}"
                else:
                    result[key] = "***masked***"
            else:
                result[key] = value
        return result


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance.

    Using lru_cache ensures we only read and parse the environment once
    per process, avoiding repeated file I/O and validation.

    Returns:
        Configured Settings instance
    """
    return Settings()


def reload_settings() -> Settings:
    """Force reload settings from environment.

    Useful in testing or when environment changes during runtime.
    Clears the cache and returns fresh Settings.

    Returns:
        Freshly loaded Settings instance
    """
    get_settings.cache_clear()
    return get_settings()
