"""Tests for thread grouping and bounded expansion.

Validates that tweets are correctly grouped by conversation,
threads are expanded within bounds, and quoted tweets are handled.
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from app.models import ExpandedThread, QuotedTweetRef, RawTweet
from app.thread_expander import (
    ExpansionResult,
    ThreadExpander,
    build_quoted_tweet_ref,
    collect_quoted_tweet_ids,
    find_provisional_root,
    group_tweets_by_conversation,
    merge_unique_tweets,
)


class TestGroupTweetsByConversation:
    """Tests for conversation grouping."""

    def test_empty_list_returns_empty_dict(self) -> None:
        """Empty tweet list returns empty groups."""
        result = group_tweets_by_conversation([])

        assert result == {}

    def test_single_tweet_single_group(self) -> None:
        """Single tweet goes into one group."""
        tweet = RawTweet(
            tweet_id="1",
            conversation_id="conv_1",
            author_handle="user",
            created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
            full_text="Hello",
        )

        result = group_tweets_by_conversation([tweet])

        assert "conv_1" in result
        assert len(result["conv_1"]) == 1
        assert result["conv_1"][0].tweet_id == "1"

    def test_multiple_tweets_same_conversation(self) -> None:
        """Multiple tweets in same conversation grouped together."""
        tweets = [
            RawTweet(
                tweet_id="1",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                full_text="First",
            ),
            RawTweet(
                tweet_id="2",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 5, 0, tzinfo=timezone.utc),
                full_text="Second",
            ),
        ]

        result = group_tweets_by_conversation(tweets)

        assert len(result) == 1
        assert len(result["conv_1"]) == 2

    def test_tweets_sorted_by_created_at(self) -> None:
        """Tweets within group sorted chronologically."""
        tweets = [
            RawTweet(
                tweet_id="2",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 5, 0, tzinfo=timezone.utc),
                full_text="Second",
            ),
            RawTweet(
                tweet_id="1",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                full_text="First",
            ),
        ]

        result = group_tweets_by_conversation(tweets)

        # Should be sorted, so ID 1 should be first
        assert result["conv_1"][0].tweet_id == "1"
        assert result["conv_1"][1].tweet_id == "2"

    def test_multiple_conversations(self) -> None:
        """Tweets split into multiple conversation groups."""
        tweets = [
            RawTweet(
                tweet_id="1",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                full_text="Conv 1 tweet",
            ),
            RawTweet(
                tweet_id="2",
                conversation_id="conv_2",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 5, 0, tzinfo=timezone.utc),
                full_text="Conv 2 tweet",
            ),
        ]

        result = group_tweets_by_conversation(tweets)

        assert len(result) == 2
        assert "conv_1" in result
        assert "conv_2" in result


class TestFindProvisionalRoot:
    """Tests for finding provisional root."""

    def test_empty_list_raises(self) -> None:
        """Empty list raises ValueError."""
        with pytest.raises(ValueError):
            find_provisional_root([])

    def test_single_tweet_is_root(self) -> None:
        """Single tweet is its own root."""
        tweet = RawTweet(
            tweet_id="1",
            conversation_id="conv_1",
            author_handle="user",
            created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
            full_text="Hello",
        )

        result = find_provisional_root([tweet])

        assert result.tweet_id == "1"

    def test_earliest_tweet_is_root(self) -> None:
        """Earliest tweet by timestamp is root."""
        tweets = [
            RawTweet(
                tweet_id="2",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 5, 0, tzinfo=timezone.utc),
                full_text="Second",
            ),
            RawTweet(
                tweet_id="1",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                full_text="First",
            ),
            RawTweet(
                tweet_id="3",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 10, 0, tzinfo=timezone.utc),
                full_text="Third",
            ),
        ]

        result = find_provisional_root(tweets)

        assert result.tweet_id == "1"


class TestMergeUniqueTweets:
    """Tests for merging tweet lists."""

    def test_merge_empty_into_empty(self) -> None:
        """Merging two empty lists."""
        result, added = merge_unique_tweets([], [])

        assert result == []
        assert added == 0

    def test_merge_new_into_existing(self) -> None:
        """Add new tweets to existing list."""
        existing = [
            RawTweet(
                tweet_id="1",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                full_text="First",
            )
        ]
        new = [
            RawTweet(
                tweet_id="2",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 5, 0, tzinfo=timezone.utc),
                full_text="Second",
            )
        ]

        result, added = merge_unique_tweets(existing, new)

        assert added == 1
        assert len(result) == 2

    def test_merge_skips_duplicates(self) -> None:
        """Duplicate tweet IDs not added."""
        existing = [
            RawTweet(
                tweet_id="1",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                full_text="First",
            )
        ]
        new = [
            RawTweet(
                tweet_id="1",  # Same ID
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                full_text="Duplicate",
            )
        ]

        result, added = merge_unique_tweets(existing, new)

        assert added == 0
        assert len(result) == 1

    def test_merge_re_sorts(self) -> None:
        """Result is sorted after merge."""
        existing = [
            RawTweet(
                tweet_id="2",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 5, 0, tzinfo=timezone.utc),
                full_text="Second",
            )
        ]
        new = [
            RawTweet(
                tweet_id="1",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                full_text="First",
            )
        ]

        result, added = merge_unique_tweets(existing, new)

        assert result[0].tweet_id == "1"
        assert result[1].tweet_id == "2"


class TestCollectQuotedTweetIds:
    """Tests for collecting quoted tweet IDs."""

    def test_no_quotes_returns_empty(self) -> None:
        """Empty list when no quoted tweets."""
        tweets = [
            RawTweet(
                tweet_id="1",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                full_text="Hello",
                is_quote_tweet=False,
            )
        ]

        result = collect_quoted_tweet_ids(tweets)

        assert result == []

    def test_collects_quote_ids(self) -> None:
        """Collect quoted tweet IDs."""
        tweets = [
            RawTweet(
                tweet_id="1",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                full_text="Quote tweet",
                is_quote_tweet=True,
                quoted_tweet_id="quoted_123",
            )
        ]

        result = collect_quoted_tweet_ids(tweets)

        assert result == ["quoted_123"]

    def test_deduplicates_quote_ids(self) -> None:
        """Same quoted ID only appears once."""
        tweets = [
            RawTweet(
                tweet_id="1",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                full_text="Quote 1",
                is_quote_tweet=True,
                quoted_tweet_id="quoted_123",
            ),
            RawTweet(
                tweet_id="2",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 5, 0, tzinfo=timezone.utc),
                full_text="Quote 2",
                is_quote_tweet=True,
                quoted_tweet_id="quoted_123",  # Same ID
            ),
        ]

        result = collect_quoted_tweet_ids(tweets)

        assert result == ["quoted_123"]

    def test_skips_none_quote_ids(self) -> None:
        """Skip entries where quoted_tweet_id is None."""
        tweets = [
            RawTweet(
                tweet_id="1",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                full_text="Quote",
                is_quote_tweet=True,
                quoted_tweet_id=None,
            )
        ]

        result = collect_quoted_tweet_ids(tweets)

        assert result == []


class TestBuildQuotedTweetRef:
    """Tests for building QuotedTweetRef from API data."""

    def test_basic_tweet(self) -> None:
        """Build reference from basic tweet data."""
        tweet_data = {
            "id": "quoted_123",
            "text": "Original quoted tweet",
            "author_id": "user_456",
        }

        result = build_quoted_tweet_ref(tweet_data, None)

        assert result.tweet_id == "quoted_123"
        assert result.full_text == "Original quoted tweet"
        assert result.author_handle == "user_456"
        assert result.has_media is False

    def test_tweet_with_media(self) -> None:
        """Build reference with media info."""
        tweet_data = {
            "id": "quoted_123",
            "text": "Photo tweet",
            "author_id": "user_456",
            "attachments": {
                "media_keys": ["3_abc"]
            },
        }
        includes = {
            "media": [{"media_key": "3_abc", "type": "photo"}]
        }

        result = build_quoted_tweet_ref(tweet_data, includes)

        assert result.has_media is True
        assert result.media_types == ["photo"]

    def test_tweet_with_urls(self) -> None:
        """Extract URLs from entities."""
        tweet_data = {
            "id": "quoted_123",
            "text": "Link: https://t.co/abc",
            "entities": {
                "urls": [
                    {
                        "expanded_url": "https://example.com/article",
                        "display_url": "example.com/article",
                    }
                ]
            },
        }

        result = build_quoted_tweet_ref(tweet_data, None)

        assert result.urls == ["https://example.com/article"]


class TestThreadExpander:
    """Tests for ThreadExpander orchestration."""

    def test_expand_single_conversation_no_expansion(self) -> None:
        """Expand conversation with no additional tweets found."""
        # Setup mock client
        mock_client = MagicMock()
        mock_settings = MagicMock()
        mock_settings.max_thread_depth = 3
        mock_settings.max_latest_tweets = 150

        # Initial tweets
        initial_tweets = [
            RawTweet(
                tweet_id="1",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                full_text="Hello",
            )
        ]

        # Mock response returns no new tweets in conversation
        mock_client.get_latest_tweets.return_value = {"data": []}

        expander = ThreadExpander(mock_client, mock_settings)
        result = expander.expand_conversation(
            conversation_id="conv_1",
            initial_tweets=initial_tweets,
            author_handle="user",
            author_user_id="user_123",
        )

        assert result.expansion_depth == 0
        assert "initial_fetch_group" in result.reason_flags
        assert len(result.thread.tweets) == 1

    def test_expand_with_quoted_tweets(self) -> None:
        """Expand quoted tweets when enabled."""
        mock_client = MagicMock()
        mock_settings = MagicMock()
        mock_settings.max_thread_depth = 3
        mock_settings.max_latest_tweets = 150
        mock_settings.max_quoted_expansions_per_run = 5

        # Tweets with quotes
        tweets = [
            RawTweet(
                tweet_id="1",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                full_text="Quote tweet",
                is_quote_tweet=True,
                quoted_tweet_id="quoted_123",
            )
        ]

        # Mock quoted tweet fetch
        mock_client.get_latest_tweets.return_value = {"data": []}
        mock_client.get_tweet_by_id.return_value = {
            "id": "quoted_123",
            "text": "Original tweet",
        }

        expander = ThreadExpander(mock_client, mock_settings)

        # Test expand_quoted_tweets directly
        quoted_refs, failed, attempted = expander.expand_quoted_tweets(tweets, max_quotes=5)

        assert attempted == 1
        assert len(quoted_refs) == 1
        assert quoted_refs[0].tweet_id == "quoted_123"
        assert failed == []

    def test_expand_quoted_tweets_respects_cap(self) -> None:
        """Quoted tweet expansion respects max_quotes cap."""
        mock_client = MagicMock()
        mock_settings = MagicMock()

        # Multiple tweets with quotes
        tweets = [
            RawTweet(
                tweet_id="1",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                full_text="Quote 1",
                is_quote_tweet=True,
                quoted_tweet_id="quoted_1",
            ),
            RawTweet(
                tweet_id="2",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 5, 0, tzinfo=timezone.utc),
                full_text="Quote 2",
                is_quote_tweet=True,
                quoted_tweet_id="quoted_2",
            ),
        ]

        mock_client.get_tweet_by_id.return_value = {"id": "quoted_1", "text": "Q1"}

        expander = ThreadExpander(mock_client, mock_settings)
        quoted_refs, failed, attempted = expander.expand_quoted_tweets(tweets, max_quotes=1)

        # Should only attempt 1 due to cap
        assert attempted == 1
        assert len(quoted_refs) == 1

    def test_expand_quoted_tweets_graceful_failure(self) -> None:
        """Continue when quoted tweet fetch fails."""
        mock_client = MagicMock()
        mock_settings = MagicMock()

        tweets = [
            RawTweet(
                tweet_id="1",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                full_text="Quote tweet",
                is_quote_tweet=True,
                quoted_tweet_id="quoted_123",
            )
        ]

        from app.x_client import XAPIError
        mock_client.get_tweet_by_id.side_effect = XAPIError("Not found", 404)

        expander = ThreadExpander(mock_client, mock_settings)
        quoted_refs, failed, attempted = expander.expand_quoted_tweets(tweets, max_quotes=5)

        assert attempted == 1
        assert len(quoted_refs) == 0
        assert failed == ["quoted_123"]

    def test_expand_threads_multiple_conversations(self) -> None:
        """Expand multiple conversations."""
        mock_client = MagicMock()
        mock_settings = MagicMock()
        mock_settings.max_thread_depth = 3
        mock_settings.max_latest_tweets = 150
        mock_settings.max_quoted_expansions_per_run = 5

        # Tweets in two conversations
        tweets = [
            RawTweet(
                tweet_id="1",
                conversation_id="conv_1",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                full_text="Conv 1",
            ),
            RawTweet(
                tweet_id="2",
                conversation_id="conv_2",
                author_handle="user",
                created_at=datetime(2024, 3, 15, 12, 5, 0, tzinfo=timezone.utc),
                full_text="Conv 2",
            ),
        ]

        mock_client.get_latest_tweets.return_value = {"data": []}

        expander = ThreadExpander(mock_client, mock_settings)
        results = expander.expand_threads(
            tweets=tweets,
            author_handle="user",
            author_user_id="user_123",
            expand_quotes=False,
        )

        assert len(results) == 2


class TestExpansionResult:
    """Tests for ExpansionResult dataclass."""

    def test_result_creation(self) -> None:
        """Create expansion result with all fields."""
        thread = ExpandedThread(
            root_conversation_id="conv_1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv_1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Hello",
                )
            ],
        )

        result = ExpansionResult(
            thread=thread,
            expansion_depth=2,
            reason_flags=["initial_fetch_group", "added_same_conversation_tweets"],
            quoted_tweets_attempted=3,
            quoted_tweets_expanded=2,
            failed_quoted_ids=["failed_123"],
        )

        assert result.expansion_depth == 2
        assert len(result.reason_flags) == 2
        assert result.quoted_tweets_attempted == 3
        assert result.quoted_tweets_expanded == 2
        assert result.failed_quoted_ids == ["failed_123"]
