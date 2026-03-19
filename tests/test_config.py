"""Tests for configuration management.

Validates settings loading, environment parsing, and hard cap enforcement.
"""

from __future__ import annotations

import os
from typing import Generator

import pytest
from pydantic import ValidationError

from app.config import Settings, get_settings, reload_settings


@pytest.fixture(autouse=True)
def clear_settings_cache() -> Generator[None, None, None]:
    """Clear settings cache before and after each test."""
    # Clear any cached settings
    get_settings.cache_clear()
    yield
    # Clean up environment and cache after test
    get_settings.cache_clear()


class TestSettingsDefaults:
    """Tests for default settings values."""

    def test_default_max_values_positive(self) -> None:
        """All max limit settings should have positive defaults."""
        settings = Settings()

        assert settings.max_latest_tweets > 0
        assert settings.max_thread_depth >= 0
        assert settings.max_quoted_expansions_per_run >= 0
        assert settings.max_media_ocr_per_run >= 0
        assert settings.max_llm_fallbacks_per_run >= 0

    def test_default_cue_words_present(self) -> None:
        """Default cue words should be populated."""
        settings = Settings()

        assert len(settings.cue_words) > 0
        assert "book" in settings.cue_words
        assert "reading" in settings.cue_words
        assert "author" in settings.cue_words

    def test_default_allowed_domains_present(self) -> None:
        """Default allowed domains should be populated."""
        settings = Settings()

        assert len(settings.allowed_link_domains) > 0
        assert "jstor.org" in settings.allowed_link_domains
        assert "doi.org" in settings.allowed_link_domains

    def test_default_log_level(self) -> None:
        """Default log level should be INFO."""
        settings = Settings()

        assert settings.log_level == "INFO"

    def test_bearer_token_none_by_default(self) -> None:
        """Bearer token should default to None."""
        settings = Settings()

        assert settings.x_api_bearer_token is None

    def test_default_api_base_url(self) -> None:
        """Default API base URL should be X API v2."""
        settings = Settings()

        assert settings.x_api_base_url == "https://api.x.com/2"

    def test_default_http_timeout(self) -> None:
        """Default HTTP timeout should be 30 seconds."""
        settings = Settings()

        assert settings.http_timeout_seconds == 30


class TestEnvironmentParsing:
    """Tests for environment variable parsing."""

    def test_comma_separated_cue_words(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """CUE_WORDS env var should be parsed as comma-separated."""
        monkeypatch.setenv("CUE_WORDS", "word1, word2,word3")
        get_settings.cache_clear()

        settings = Settings()

        assert settings.cue_words == ["word1", "word2", "word3"]

    def test_comma_separated_domains(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """ALLOWED_LINK_DOMAINS env var should be parsed as comma-separated."""
        monkeypatch.setenv("ALLOWED_LINK_DOMAINS", "example.com, test.org")
        get_settings.cache_clear()

        settings = Settings()

        assert settings.allowed_link_domains == ["example.com", "test.org"]

    def test_single_value_cue_words(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Single cue word without commas should work."""
        monkeypatch.setenv("CUE_WORDS", "book")
        get_settings.cache_clear()

        settings = Settings()

        assert settings.cue_words == ["book"]

    def test_whitespace_trimmed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Whitespace around comma-separated values should be trimmed."""
        monkeypatch.setenv("CUE_WORDS", "  book  ,  article  , paper ")
        get_settings.cache_clear()

        settings = Settings()

        assert settings.cue_words == ["book", "article", "paper"]

    def test_empty_values_filtered(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Empty values from extra commas should be filtered out."""
        monkeypatch.setenv("CUE_WORDS", "book,,article")
        get_settings.cache_clear()

        settings = Settings()

        assert settings.cue_words == ["book", "article"]

    def test_int_parsing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Integer settings should be parsed from env."""
        monkeypatch.setenv("MAX_LATEST_TWEETS", "200")
        get_settings.cache_clear()

        settings = Settings()

        assert settings.max_latest_tweets == 200

    def test_log_level_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """LOG_LEVEL should be read from env."""
        monkeypatch.setenv("LOG_LEVEL", "DEBUG")
        get_settings.cache_clear()

        settings = Settings()

        assert settings.log_level == "DEBUG"


class TestValidation:
    """Tests for settings validation."""

    def test_max_latest_tweets_min_bound(self) -> None:
        """max_latest_tweets must be at least 1."""
        with pytest.raises(ValidationError) as exc_info:
            Settings(max_latest_tweets=0)
        assert "max_latest_tweets" in str(exc_info.value)

    def test_max_thread_depth_negative_rejected(self) -> None:
        """max_thread_depth cannot be negative."""
        with pytest.raises(ValidationError) as exc_info:
            Settings(max_thread_depth=-1)
        assert "max_thread_depth" in str(exc_info.value)

    def test_max_quoted_expansions_negative_rejected(self) -> None:
        """max_quoted_expansions_per_run cannot be negative."""
        with pytest.raises(ValidationError) as exc_info:
            Settings(max_quoted_expansions_per_run=-1)
        assert "max_quoted_expansions_per_run" in str(exc_info.value)

    def test_max_media_ocr_negative_rejected(self) -> None:
        """max_media_ocr_per_run cannot be negative."""
        with pytest.raises(ValidationError) as exc_info:
            Settings(max_media_ocr_per_run=-1)
        assert "max_media_ocr_per_run" in str(exc_info.value)

    def test_max_llm_fallbacks_negative_rejected(self) -> None:
        """max_llm_fallbacks_per_run cannot be negative."""
        with pytest.raises(ValidationError) as exc_info:
            Settings(max_llm_fallbacks_per_run=-1)
        assert "max_llm_fallbacks_per_run" in str(exc_info.value)

    def test_invalid_log_level_rejected(self) -> None:
        """log_level must be a valid level."""
        with pytest.raises(ValidationError) as exc_info:
            Settings(log_level="INVALID")
        assert "log_level" in str(exc_info.value)

    def test_valid_log_levels_accepted(self) -> None:
        """Valid log levels should be accepted."""
        for level in ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]:
            settings = Settings(log_level=level)
            assert settings.log_level == level


class TestMaskedDict:
    """Tests for settings masking."""

    def test_bearer_token_masked(self) -> None:
        """Bearer token should be masked in masked_dict."""
        settings = Settings(x_api_bearer_token="my_secret_token_here")
        masked = settings.masked_dict()

        assert "my_secret_token" not in str(masked["x_api_bearer_token"])
        assert "..." in masked["x_api_bearer_token"]
        # Should show first 4 and last 4 chars
        assert masked["x_api_bearer_token"].startswith("my_s")
        assert masked["x_api_bearer_token"].endswith("here")

    def test_short_token_fully_masked(self) -> None:
        """Short tokens should be fully masked."""
        settings = Settings(x_api_bearer_token="short")
        masked = settings.masked_dict()

        assert masked["x_api_bearer_token"] == "***masked***"

    def test_none_token_shown_as_none(self) -> None:
        """None token should remain None in masked_dict."""
        settings = Settings(x_api_bearer_token=None)
        masked = settings.masked_dict()

        assert masked["x_api_bearer_token"] is None

    def test_other_fields_not_masked(self) -> None:
        """Non-sensitive fields should not be masked."""
        settings = Settings(max_latest_tweets=150, log_level="DEBUG")
        masked = settings.masked_dict()

        assert masked["max_latest_tweets"] == 150
        assert masked["log_level"] == "DEBUG"


class TestCachedSettings:
    """Tests for cached get_settings function."""

    def test_settings_cached(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """get_settings should return cached instance."""
        get_settings.cache_clear()

        settings1 = get_settings()
        settings2 = get_settings()

        assert settings1 is settings2

    def test_reload_settings_clears_cache(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """reload_settings should clear cache and return fresh instance."""
        get_settings.cache_clear()

        settings1 = get_settings()
        settings2 = reload_settings()

        assert settings1 is not settings2
