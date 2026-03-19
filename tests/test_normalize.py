"""Tests for X API response normalization.

Validates that raw X API responses are correctly transformed into
RawTweet models with all fields properly mapped.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.normalize import (
    extract_media_info,
    extract_public_metrics,
    extract_referenced_tweet_info,
    extract_urls_from_entities,
    normalize_tweet,
    normalize_tweets_response,
    parse_created_at,
)
from app.models import RawTweet


class TestParseCreatedAt:
    """Tests for timestamp parsing."""

    def test_parse_iso8601_with_milliseconds(self) -> None:
        """Parse ISO 8601 timestamp with milliseconds."""
        result = parse_created_at("2024-03-15T14:30:00.000Z")

        assert result.year == 2024
        assert result.month == 3
        assert result.day == 15
        assert result.hour == 14
        assert result.minute == 30
        assert result.tzinfo == timezone.utc

    def test_parse_iso8601_without_milliseconds(self) -> None:
        """Parse ISO 8601 timestamp without milliseconds."""
        result = parse_created_at("2024-03-15T14:30:00Z")

        assert result.year == 2024
        assert result.month == 3
        assert result.day == 15
        assert result.tzinfo == timezone.utc

    def test_parse_microseconds_truncation(self) -> None:
        """Parse timestamp with more than 6 decimal places."""
        result = parse_created_at("2024-03-15T14:30:00.123456789Z")

        assert result.year == 2024
        assert result.microsecond == 123456


class TestExtractUrlsFromEntities:
    """Tests for URL extraction."""

    def test_extract_expanded_urls(self) -> None:
        """Prefer expanded_url over display_url."""
        entities = {
            "urls": [
                {
                    "start": 10,
                    "end": 33,
                    "url": "https://t.co/abc123",
                    "expanded_url": "https://example.com/article",
                    "display_url": "example.com/article",
                }
            ]
        }

        result = extract_urls_from_entities(entities)

        assert result == ["https://example.com/article"]

    def test_extract_multiple_urls(self) -> None:
        """Extract multiple URLs from entities."""
        entities = {
            "urls": [
                {"expanded_url": "https://first.com"},
                {"expanded_url": "https://second.com"},
            ]
        }

        result = extract_urls_from_entities(entities)

        assert result == ["https://first.com", "https://second.com"]

    def test_empty_entities(self) -> None:
        """Return empty list for None entities."""
        result = extract_urls_from_entities(None)

        assert result == []

    def test_no_urls_in_entities(self) -> None:
        """Return empty list when no urls key present."""
        entities = {"mentions": [{"username": "test"}]}

        result = extract_urls_from_entities(entities)

        assert result == []

    def test_fallback_to_display_url(self) -> None:
        """Use display_url when expanded_url missing."""
        entities = {
            "urls": [
                {
                    "display_url": "example.com/page",
                }
            ]
        }

        result = extract_urls_from_entities(entities)

        assert result == ["https://example.com/page"]


class TestExtractMediaInfo:
    """Tests for media extraction."""

    def test_no_attachments(self) -> None:
        """Return False and empty lists when no attachments."""
        tweet = {"id": "123", "text": "Hello"}

        has_media, keys, types, urls = extract_media_info(tweet, None)

        assert has_media is False
        assert keys == []
        assert types == []
        assert urls == []

    def test_media_with_includes(self) -> None:
        """Extract media types and URLs from includes."""
        tweet = {
            "attachments": {
                "media_keys": ["3_123", "3_456"]
            }
        }
        includes = {
            "media": [
                {"media_key": "3_123", "type": "photo", "url": "https://example.com/1.jpg"},
                {"media_key": "3_456", "type": "photo", "url": "https://example.com/2.jpg"},
            ]
        }

        has_media, keys, types, urls = extract_media_info(tweet, includes)

        assert has_media is True
        assert keys == ["3_123", "3_456"]
        assert types == ["photo", "photo"]
        assert urls == ["https://example.com/1.jpg", "https://example.com/2.jpg"]

    def test_media_without_includes(self) -> None:
        """Use unknown type and None URL when includes not available."""
        tweet = {
            "attachments": {
                "media_keys": ["3_123"]
            }
        }

        has_media, keys, types, urls = extract_media_info(tweet, None)

        assert has_media is True
        assert keys == ["3_123"]
        assert types == ["unknown"]
        assert urls == [None]


class TestExtractReferencedTweetInfo:
    """Tests for referenced tweet extraction (replies, quotes)."""

    def test_regular_tweet_no_references(self) -> None:
        """Regular tweet has no reply or quote info."""
        tweet = {"id": "123", "text": "Hello"}

        is_reply, reply_id, is_quote, quote_id, reply_user = extract_referenced_tweet_info(tweet)

        assert is_reply is False
        assert reply_id is None
        assert is_quote is False
        assert quote_id is None
        assert reply_user is None

    def test_reply_tweet(self) -> None:
        """Extract reply information."""
        tweet = {
            "referenced_tweets": [
                {"type": "replied_to", "id": "parent_123"}
            ]
        }

        is_reply, reply_id, is_quote, quote_id, reply_user = extract_referenced_tweet_info(tweet)

        assert is_reply is True
        assert reply_id == "parent_123"
        assert is_quote is False
        assert quote_id is None

    def test_quote_tweet(self) -> None:
        """Extract quote information."""
        tweet = {
            "referenced_tweets": [
                {"type": "quoted", "id": "quoted_456"}
            ]
        }

        is_reply, reply_id, is_quote, quote_id, reply_user = extract_referenced_tweet_info(tweet)

        assert is_reply is False
        assert reply_id is None
        assert is_quote is True
        assert quote_id == "quoted_456"

    def test_reply_to_quote_tweet(self) -> None:
        """Tweet that is both a reply and contains a quote."""
        tweet = {
            "referenced_tweets": [
                {"type": "replied_to", "id": "parent_123"},
                {"type": "quoted", "id": "quoted_456"}
            ]
        }

        is_reply, reply_id, is_quote, quote_id, reply_user = extract_referenced_tweet_info(tweet)

        assert is_reply is True
        assert reply_id == "parent_123"
        assert is_quote is True
        assert quote_id == "quoted_456"


class TestExtractPublicMetrics:
    """Tests for metrics extraction."""

    def test_full_metrics(self) -> None:
        """Extract all public metrics."""
        tweet = {
            "public_metrics": {
                "like_count": 42,
                "retweet_count": 12,
                "reply_count": 5,
                "quote_count": 3,
            }
        }

        result = extract_public_metrics(tweet)

        assert result["like_count"] == 42
        assert result["repost_count"] == 12
        assert result["reply_count"] == 5
        assert result["quote_count"] == 3

    def test_repost_count_alias(self) -> None:
        """Handle repost_count field name variation."""
        tweet = {
            "public_metrics": {
                "repost_count": 15,
            }
        }

        result = extract_public_metrics(tweet)

        assert result["repost_count"] == 15

    def test_missing_metrics_defaults_to_zero(self) -> None:
        """Default to 0 when metrics missing."""
        tweet = {}

        result = extract_public_metrics(tweet)

        assert result["like_count"] == 0
        assert result["repost_count"] == 0
        assert result["reply_count"] == 0
        assert result["quote_count"] == 0


class TestNormalizeTweet:
    """Tests for full tweet normalization."""

    def test_normalize_simple_tweet(self) -> None:
        """Normalize a basic tweet without media or references."""
        tweet = {
            "id": "1234567890",
            "text": "Just a simple tweet about books.",
            "created_at": "2024-03-15T14:30:00.000Z",
            "conversation_id": "1234567890",
            "lang": "en",
            "author_id": "9876543210",
            "public_metrics": {
                "like_count": 10,
                "retweet_count": 2,
                "reply_count": 1,
                "quote_count": 0,
            },
        }

        result = normalize_tweet(tweet, "book_reader")

        assert isinstance(result, RawTweet)
        assert result.tweet_id == "1234567890"
        assert result.author_handle == "book_reader"
        assert result.full_text == "Just a simple tweet about books."
        assert result.lang == "en"
        assert result.is_reply is False
        assert result.is_quote_tweet is False
        assert result.has_media is False
        assert result.like_count == 10
        assert result.repost_count == 2
        assert result.raw_source == tweet

    def test_normalize_tweet_with_urls(self) -> None:
        """Normalize tweet with URL entities."""
        tweet = {
            "id": "123",
            "text": "Check out this article https://t.co/abc",
            "created_at": "2024-03-15T14:30:00.000Z",
            "conversation_id": "123",
            "entities": {
                "urls": [
                    {
                        "expanded_url": "https://example.com/article",
                        "display_url": "example.com/article",
                    }
                ]
            },
        }

        result = normalize_tweet(tweet, "user")

        assert result.urls == ["https://example.com/article"]

    def test_normalize_reply_tweet(self) -> None:
        """Normalize a reply tweet."""
        tweet = {
            "id": "456",
            "text": "Replying to the thread",
            "created_at": "2024-03-15T14:30:00.000Z",
            "conversation_id": "123",
            "referenced_tweets": [
                {"type": "replied_to", "id": "parent_123"}
            ],
        }

        result = normalize_tweet(tweet, "user")

        assert result.is_reply is True
        assert result.in_reply_to_tweet_id == "parent_123"
        assert result.is_quote_tweet is False

    def test_normalize_quote_tweet(self) -> None:
        """Normalize a quote tweet."""
        tweet = {
            "id": "789",
            "text": "Interesting point here",
            "created_at": "2024-03-15T14:30:00.000Z",
            "conversation_id": "789",
            "referenced_tweets": [
                {"type": "quoted", "id": "quoted_456"}
            ],
        }

        result = normalize_tweet(tweet, "user")

        assert result.is_quote_tweet is True
        assert result.quoted_tweet_id == "quoted_456"
        assert result.is_reply is False

    def test_normalize_tweet_with_media(self) -> None:
        """Normalize tweet with media attachments."""
        tweet = {
            "id": "101",
            "text": "Check out this book cover",
            "created_at": "2024-03-15T14:30:00.000Z",
            "conversation_id": "101",
            "attachments": {
                "media_keys": ["3_abc123"]
            },
        }
        includes = {
            "media": [
                {"media_key": "3_abc123", "type": "photo"}
            ]
        }

        result = normalize_tweet(tweet, "user", includes)

        assert result.has_media is True
        assert result.media_keys == ["3_abc123"]
        assert result.media_types == ["photo"]

    def test_normalize_preserves_raw_source(self) -> None:
        """Raw source field preserves original API response."""
        tweet = {
            "id": "123",
            "text": "Test",
            "created_at": "2024-03-15T14:30:00.000Z",
            "conversation_id": "123",
        }

        result = normalize_tweet(tweet, "user")

        assert result.raw_source == tweet


class TestNormalizeTweetsResponse:
    """Tests for batch normalization."""

    def test_normalize_multiple_tweets(self) -> None:
        """Normalize a response with multiple tweets."""
        response = {
            "data": [
                {
                    "id": "1",
                    "text": "First tweet",
                    "created_at": "2024-03-15T14:30:00.000Z",
                    "conversation_id": "1",
                },
                {
                    "id": "2",
                    "text": "Second tweet",
                    "created_at": "2024-03-15T14:35:00.000Z",
                    "conversation_id": "1",
                },
            ],
            "includes": {},
        }

        result = normalize_tweets_response(response, "user")

        assert len(result) == 2
        assert result[0].tweet_id == "1"
        assert result[1].tweet_id == "2"

    def test_normalize_empty_response(self) -> None:
        """Handle empty tweets list."""
        response = {"data": []}

        result = normalize_tweets_response(response, "user")

        assert result == []

    def test_normalize_with_includes(self) -> None:
        """Pass includes through to individual normalization."""
        response = {
            "data": [
                {
                    "id": "1",
                    "text": "Tweet with media",
                    "created_at": "2024-03-15T14:30:00.000Z",
                    "conversation_id": "1",
                    "attachments": {"media_keys": ["3_abc"]},
                }
            ],
            "includes": {
                "media": [{"media_key": "3_abc", "type": "photo"}]
            },
        }

        result = normalize_tweets_response(response, "user")

        assert len(result) == 1
        assert result[0].has_media is True
