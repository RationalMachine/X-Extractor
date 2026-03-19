"""Tests for Pydantic models.

Validates model instantiation, validation rules, and normalization logic.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.models import (
    CandidateDecision,
    ConfidenceTier,
    ExpandedThread,
    MediaCandidate,
    QuotedTweetRef,
    RawTweet,
    ReferenceExtraction,
    ReferenceType,
    RunMetrics,
)


class TestRawTweet:
    """Tests for RawTweet model."""

    def test_valid_raw_tweet_parses(self) -> None:
        """Valid RawTweet with all fields should parse correctly."""
        tweet = RawTweet(
            tweet_id="1234567890",
            conversation_id="1234567890",
            author_handle="geopolitics_wonk",
            created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
            full_text="Just finished reading The Guns of August. Incredible detail on WWI outbreak.",
            lang="en",
            is_reply=False,
            is_quote_tweet=False,
            has_media=False,
            like_count=42,
            repost_count=12,
            reply_count=5,
            quote_count=3,
        )

        assert tweet.tweet_id == "1234567890"
        assert tweet.author_handle == "geopolitics_wonk"
        assert tweet.full_text.startswith("Just finished")
        assert tweet.like_count == 42

    def test_whitespace_stripping(self) -> None:
        """Text fields should have surrounding whitespace stripped."""
        tweet = RawTweet(
            tweet_id="123",
            conversation_id="123",
            author_handle="  user_name  ",
            created_at=datetime.now(timezone.utc),
            full_text="  Some text with whitespace  ",
        )

        assert tweet.author_handle == "user_name"
        assert tweet.full_text == "Some text with whitespace"

    def test_negative_counts_rejected(self) -> None:
        """Negative engagement counts should raise ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            RawTweet(
                tweet_id="123",
                conversation_id="123",
                author_handle="user",
                created_at=datetime.now(timezone.utc),
                full_text="Test",
                like_count=-1,
            )
        assert "like_count" in str(exc_info.value)

    def test_quote_tweet_normalization(self) -> None:
        """When is_quote_tweet is False, quoted_tweet_id should be None."""
        tweet = RawTweet(
            tweet_id="123",
            conversation_id="123",
            author_handle="user",
            created_at=datetime.now(timezone.utc),
            full_text="Test",
            is_quote_tweet=False,
            quoted_tweet_id="some_id",  # Should be normalized to None
        )

        assert tweet.quoted_tweet_id is None

    def test_quote_tweet_preserved_when_true(self) -> None:
        """When is_quote_tweet is True, quoted_tweet_id should be preserved."""
        tweet = RawTweet(
            tweet_id="123",
            conversation_id="123",
            author_handle="user",
            created_at=datetime.now(timezone.utc),
            full_text="Test",
            is_quote_tweet=True,
            quoted_tweet_id="quoted_123",
        )

        assert tweet.quoted_tweet_id == "quoted_123"

    def test_reply_normalization(self) -> None:
        """When is_reply is False, reply fields should be None."""
        tweet = RawTweet(
            tweet_id="123",
            conversation_id="123",
            author_handle="user",
            created_at=datetime.now(timezone.utc),
            full_text="Test",
            is_reply=False,
            in_reply_to_tweet_id="parent_123",
            in_reply_to_user_handle="other_user",
        )

        assert tweet.in_reply_to_tweet_id is None
        assert tweet.in_reply_to_user_handle is None

    def test_reply_preserved_when_true(self) -> None:
        """When is_reply is True, reply fields should be preserved."""
        tweet = RawTweet(
            tweet_id="123",
            conversation_id="123",
            author_handle="user",
            created_at=datetime.now(timezone.utc),
            full_text="Test",
            is_reply=True,
            in_reply_to_tweet_id="parent_123",
            in_reply_to_user_handle="other_user",
        )

        assert tweet.in_reply_to_tweet_id == "parent_123"
        assert tweet.in_reply_to_user_handle == "other_user"

    def test_default_lists(self) -> None:
        """List fields should default to empty lists."""
        tweet = RawTweet(
            tweet_id="123",
            conversation_id="123",
            author_handle="user",
            created_at=datetime.now(timezone.utc),
            full_text="Test",
        )

        assert tweet.media_keys == []
        assert tweet.media_types == []
        assert tweet.urls == []

    def test_str_representation(self) -> None:
        """__str__ should provide useful summary."""
        tweet = RawTweet(
            tweet_id="123",
            conversation_id="123",
            author_handle="user",
            created_at=datetime.now(timezone.utc),
            full_text="Short text",
        )

        str_repr = str(tweet)
        assert "123" in str_repr
        assert "user" in str_repr
        assert "Short text" in str_repr


class TestExpandedThread:
    """Tests for ExpandedThread model."""

    def test_empty_tweets_rejected(self) -> None:
        """ExpandedThread with empty tweets list should raise ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            ExpandedThread(
                root_conversation_id="conv_123",
                root_tweet_id="tweet_123",
                tweets=[],  # Empty - should fail
            )
        assert "tweets" in str(exc_info.value).lower()

    def test_valid_thread_with_single_tweet(self) -> None:
        """Thread with at least one tweet should be valid."""
        tweet = RawTweet(
            tweet_id="123",
            conversation_id="123",
            author_handle="user",
            created_at=datetime.now(timezone.utc),
            full_text="Root tweet",
        )

        thread = ExpandedThread(
            root_conversation_id="123",
            root_tweet_id="123",
            tweets=[tweet],
            expansion_depth=0,
        )

        assert len(thread.tweets) == 1
        assert thread.expansion_depth == 0

    def test_all_text_parts(self) -> None:
        """all_text_parts should combine tweet and quoted tweet text."""
        tweet1 = RawTweet(
            tweet_id="1",
            conversation_id="1",
            author_handle="user",
            created_at=datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
            full_text="First tweet",
        )
        tweet2 = RawTweet(
            tweet_id="2",
            conversation_id="1",
            author_handle="user",
            created_at=datetime(2024, 1, 1, 12, 5, 0, tzinfo=timezone.utc),
            full_text="Reply tweet",
        )
        quoted = QuotedTweetRef(
            tweet_id="q1",
            author_handle="other",
            full_text="Quoted content",
        )

        thread = ExpandedThread(
            root_conversation_id="1",
            root_tweet_id="1",
            tweets=[tweet1, tweet2],
            quoted_tweets=[quoted],
        )

        parts = thread.all_text_parts()
        assert len(parts) == 3
        assert parts[0] == "First tweet"
        assert parts[1] == "Reply tweet"
        assert parts[2] == "Quoted content"

    def test_all_urls_deduplication(self) -> None:
        """all_urls should return unique URLs from all sources."""
        tweet = RawTweet(
            tweet_id="1",
            conversation_id="1",
            author_handle="user",
            created_at=datetime.now(timezone.utc),
            full_text="Test",
            urls=["https://example.com", "https://other.com"],
        )
        quoted = QuotedTweetRef(
            tweet_id="q1",
            urls=["https://example.com", "https://third.com"],  # Duplicate example.com
        )

        thread = ExpandedThread(
            root_conversation_id="1",
            root_tweet_id="1",
            tweets=[tweet],
            quoted_tweets=[quoted],
        )

        urls = thread.all_urls()
        assert len(urls) == 3
        assert "https://example.com" in urls
        assert "https://other.com" in urls
        assert "https://third.com" in urls

    def test_combined_text(self) -> None:
        """combined_text should concatenate all text with separators."""
        tweet = RawTweet(
            tweet_id="1",
            conversation_id="1",
            author_handle="user",
            created_at=datetime.now(timezone.utc),
            full_text="Root tweet",
        )
        quoted = QuotedTweetRef(
            tweet_id="q1",
            full_text="Quoted text",
        )

        thread = ExpandedThread(
            root_conversation_id="1",
            root_tweet_id="1",
            tweets=[tweet],
            quoted_tweets=[quoted],
        )

        combined = thread.combined_text()
        assert "Root tweet" in combined
        assert "Quoted text" in combined
        assert "\n\n" in combined


class TestReferenceExtraction:
    """Tests for ReferenceExtraction model."""

    def test_confidence_score_bounds(self) -> None:
        """Confidence score must be between 0 and 1."""
        # Valid at bounds
        extraction = ReferenceExtraction(
            source_tweet_id="123",
            conversation_id="123",
            reference_type=ReferenceType.BOOK,
            confidence_tier=ConfidenceTier.HIGH,
            confidence_score=0.0,
        )
        assert extraction.confidence_score == 0.0

        extraction = ReferenceExtraction(
            source_tweet_id="123",
            conversation_id="123",
            reference_type=ReferenceType.BOOK,
            confidence_tier=ConfidenceTier.HIGH,
            confidence_score=1.0,
        )
        assert extraction.confidence_score == 1.0

    def test_confidence_score_negative_rejected(self) -> None:
        """Negative confidence score should raise ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            ReferenceExtraction(
                source_tweet_id="123",
                conversation_id="123",
                reference_type=ReferenceType.BOOK,
                confidence_tier=ConfidenceTier.LOW,
                confidence_score=-0.1,
            )
        assert "confidence_score" in str(exc_info.value)

    def test_confidence_score_over_one_rejected(self) -> None:
        """Confidence score over 1 should raise ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            ReferenceExtraction(
                source_tweet_id="123",
                conversation_id="123",
                reference_type=ReferenceType.BOOK,
                confidence_tier=ConfidenceTier.HIGH,
                confidence_score=1.5,
            )
        assert "confidence_score" in str(exc_info.value)

    def test_text_field_trimming(self) -> None:
        """Text fields should be trimmed."""
        extraction = ReferenceExtraction(
            source_tweet_id="123",
            conversation_id="123",
            reference_type=ReferenceType.ARTICLE,
            confidence_tier=ConfidenceTier.MEDIUM,
            confidence_score=0.75,
            title_candidate="  The Article Title  ",
            author_candidate="  John Doe  ",
        )

        assert extraction.title_candidate == "The Article Title"
        assert extraction.author_candidate == "John Doe"

    def test_format_citation(self) -> None:
        """format_citation should create readable citation."""
        extraction = ReferenceExtraction(
            source_tweet_id="123",
            conversation_id="123",
            reference_type=ReferenceType.BOOK,
            confidence_tier=ConfidenceTier.HIGH,
            confidence_score=0.95,
            author_candidate="Barbara Tuchman",
            title_candidate="The Guns of August",
            source_candidate="Random House",
        )

        citation = extraction.format_citation()
        assert "Barbara Tuchman" in citation
        assert "The Guns of August" in citation
        assert "Random House" in citation

    def test_format_citation_unknown(self) -> None:
        """format_citation handles missing fields gracefully."""
        extraction = ReferenceExtraction(
            source_tweet_id="123",
            conversation_id="123",
            reference_type=ReferenceType.UNKNOWN,
            confidence_tier=ConfidenceTier.LOW,
            confidence_score=0.3,
        )

        citation = extraction.format_citation()
        assert "Unknown reference" in citation
        assert "123" in citation


class TestMediaCandidate:
    """Tests for MediaCandidate model."""

    def test_score_range_validation(self) -> None:
        """All score fields must be between 0 and 1."""
        # Valid
        candidate = MediaCandidate(
            owner_tweet_id="123",
            media_key="media_123",
            media_type="photo",
            text_density_score=0.8,
            line_regularity_score=0.6,
            document_likelihood_score=0.9,
        )
        assert candidate.text_density_score == 0.8

    def test_score_over_one_rejected(self) -> None:
        """Score over 1 should raise ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            MediaCandidate(
                owner_tweet_id="123",
                media_key="media_123",
                media_type="photo",
                text_density_score=1.5,
            )
        assert "text_density_score" in str(exc_info.value)

    def test_score_negative_rejected(self) -> None:
        """Negative score should raise ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            MediaCandidate(
                owner_tweet_id="123",
                media_key="media_123",
                media_type="photo",
                document_likelihood_score=-0.1,
            )
        assert "document_likelihood_score" in str(exc_info.value)

    def test_dimension_validation(self) -> None:
        """Width and height must be positive if provided."""
        with pytest.raises(ValidationError) as exc_info:
            MediaCandidate(
                owner_tweet_id="123",
                media_key="media_123",
                media_type="photo",
                width=0,
            )
        assert "width" in str(exc_info.value)

        with pytest.raises(ValidationError) as exc_info:
            MediaCandidate(
                owner_tweet_id="123",
                media_key="media_123",
                media_type="photo",
                height=-100,
            )
        assert "height" in str(exc_info.value)

    def test_aspect_ratio_calculation(self) -> None:
        """aspect_ratio property should calculate correctly."""
        candidate = MediaCandidate(
            owner_tweet_id="123",
            media_key="media_123",
            media_type="photo",
            width=1200,
            height=800,
        )

        assert candidate.aspect_ratio == 1.5

    def test_aspect_ratio_none_when_missing(self) -> None:
        """aspect_ratio should be None when dimensions missing."""
        candidate = MediaCandidate(
            owner_tweet_id="123",
            media_key="media_123",
            media_type="photo",
        )

        assert candidate.aspect_ratio is None

    def test_combined_score_calculation(self) -> None:
        """combined_score should average available scores."""
        candidate = MediaCandidate(
            owner_tweet_id="123",
            media_key="media_123",
            media_type="photo",
            text_density_score=0.8,
            document_likelihood_score=0.6,
        )

        assert candidate.combined_score == 0.7

    def test_combined_score_none_when_no_scores(self) -> None:
        """combined_score should be None when no scores available."""
        candidate = MediaCandidate(
            owner_tweet_id="123",
            media_key="media_123",
            media_type="photo",
        )

        assert candidate.combined_score is None


class TestCandidateDecision:
    """Tests for CandidateDecision model."""

    def test_negative_score_rejected(self) -> None:
        """Negative score should raise ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            CandidateDecision(
                target_id="123",
                target_type="tweet",
                is_candidate=True,
                score=-1.0,
            )
        assert "score" in str(exc_info.value)

    def test_default_reasons(self) -> None:
        """reasons should default to empty list."""
        decision = CandidateDecision(
            target_id="123",
            target_type="thread",
            is_candidate=False,
            score=0.0,
        )

        assert decision.reasons == []

    def test_notes_trimming(self) -> None:
        """notes field should be trimmed."""
        decision = CandidateDecision(
            target_id="123",
            target_type="tweet",
            is_candidate=True,
            score=0.8,
            notes="  Some notes here  ",
        )

        assert decision.notes == "Some notes here"


class TestRunMetrics:
    """Tests for RunMetrics model."""

    def test_negative_values_rejected(self) -> None:
        """All metric counters must be non-negative."""
        with pytest.raises(ValidationError) as exc_info:
            RunMetrics(tweets_fetched=-1)
        assert "tweets_fetched" in str(exc_info.value)

    def test_defaults_zero(self) -> None:
        """All counters should default to 0."""
        metrics = RunMetrics()

        assert metrics.tweets_fetched == 0
        assert metrics.references_extracted == 0
        assert metrics.llm_fallback_count == 0

    def test_increment(self) -> None:
        """increment method should add to counter."""
        metrics = RunMetrics()
        metrics.increment("tweets_fetched")

        assert metrics.tweets_fetched == 1

    def test_increment_with_amount(self) -> None:
        """increment method should accept custom amount."""
        metrics = RunMetrics()
        metrics.increment("tweets_fetched", 5)

        assert metrics.tweets_fetched == 5

    def test_increment_negative_rejected(self) -> None:
        """increment with negative amount should raise ValueError."""
        metrics = RunMetrics()

        with pytest.raises(ValueError) as exc_info:
            metrics.increment("tweets_fetched", -1)
        assert "negative" in str(exc_info.value).lower()

    def test_increment_invalid_field(self) -> None:
        """increment with invalid field should raise AttributeError."""
        metrics = RunMetrics()

        with pytest.raises(AttributeError) as exc_info:
            metrics.increment("invalid_field")
        assert "invalid_field" in str(exc_info.value)

    def test_total_api_calls_estimate(self) -> None:
        """total_api_calls_estimate should sum relevant counters."""
        metrics = RunMetrics(
            tweets_fetched=100,
            quoted_tweets_expanded=10,
            media_items_flagged_for_ocr=5,
            llm_fallback_count=2,
        )

        assert metrics.total_api_calls_estimate() == 117


class TestEnums:
    """Tests for enum types."""

    def test_reference_type_values(self) -> None:
        """ReferenceType should have expected values."""
        assert ReferenceType.BOOK.value == "book"
        assert ReferenceType.ARTICLE.value == "article"
        assert ReferenceType.LINK.value == "link"
        assert ReferenceType.PAPER.value == "paper"
        assert ReferenceType.UNKNOWN.value == "unknown"

    def test_confidence_tier_values(self) -> None:
        """ConfidenceTier should have expected values."""
        assert ConfidenceTier.HIGH.value == "high"
        assert ConfidenceTier.MEDIUM.value == "medium"
        assert ConfidenceTier.LOW.value == "low"
