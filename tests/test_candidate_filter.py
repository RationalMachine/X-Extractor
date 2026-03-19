"""Tests for candidate filtering logic.

Validates that thread scoring correctly identifies valuable content
while filtering out low-value tweets.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.candidate_filter import (
    URL_CATEGORY_ACADEMIC,
    URL_CATEGORY_GENERIC_EXTERNAL,
    URL_CATEGORY_PUBLISHER,
    URL_CATEGORY_X_MEDIA,
    URL_CATEGORY_X_STATUS,
    classify_url,
    classify_url_detailed,
    count_external_urls,
    count_urls_by_category,
    extract_thread_signals,
    filter_thread_candidates,
    has_media,
    has_quoted_tweet,
    score_thread_candidate,
)
from app.models import ExpandedThread, RawTweet


class TestClassifyUrl:
    """Tests for URL classification."""

    def test_classify_external_url(self) -> None:
        """External URLs are classified correctly."""
        assert classify_url("https://example.com/article") == URL_CATEGORY_GENERIC_EXTERNAL
        assert classify_url("https://jstor.org/stable/12345") == URL_CATEGORY_GENERIC_EXTERNAL

    def test_classify_x_media_url(self) -> None:
        """X media URLs are classified as x_media."""
        assert classify_url("https://x.com/user/status/123/photo/1") == URL_CATEGORY_X_MEDIA
        assert classify_url("https://twitter.com/user/status/123/media") == URL_CATEGORY_X_MEDIA

    def test_classify_x_status_url(self) -> None:
        """X status URLs are classified as x_status."""
        assert classify_url("https://x.com/user/status/123") == URL_CATEGORY_X_STATUS
        assert classify_url("https://twitter.com/user/status/123") == URL_CATEGORY_X_STATUS

    def test_classify_tco_url(self) -> None:
        """t.co URLs are classified as x_status."""
        assert classify_url("https://t.co/abc123") == URL_CATEGORY_X_STATUS


class TestClassifyUrlDetailed:
    """Tests for detailed URL classification with domain tiers."""

    def test_academic_domain_classification(self) -> None:
        """Academic domains are classified correctly."""
        assert classify_url_detailed("https://jstor.org/stable/12345") == URL_CATEGORY_ACADEMIC
        assert classify_url_detailed("https://doi.org/10.1234/example") == URL_CATEGORY_ACADEMIC
        assert classify_url_detailed("https://arxiv.org/abs/1234") == URL_CATEGORY_ACADEMIC
        assert classify_url_detailed("https://nature.com/articles/s41586") == URL_CATEGORY_ACADEMIC
        assert classify_url_detailed("https://cambridge.org/core/journals") == URL_CATEGORY_ACADEMIC

    def test_publisher_domain_classification(self) -> None:
        """Publisher/book domains are classified correctly."""
        assert classify_url_detailed("https://amazon.com/dp/B08N5WRWNW") == URL_CATEGORY_PUBLISHER
        assert classify_url_detailed("https://books.google.com/books?id=123") == URL_CATEGORY_PUBLISHER
        assert classify_url_detailed("https://bookshop.org/books/123") == URL_CATEGORY_PUBLISHER
        # Note: university press URLs with .edu are classified as academic (both are reasonable)
        assert classify_url_detailed("https://press.uchicago.edu/ucp/books") == URL_CATEGORY_ACADEMIC

    def test_generic_external_classification(self) -> None:
        """Generic external URLs are classified correctly."""
        assert classify_url_detailed("https://example.com/article") == URL_CATEGORY_GENERIC_EXTERNAL
        assert classify_url_detailed("https://blog.substack.com/p/post") == URL_CATEGORY_GENERIC_EXTERNAL

    def test_x_domains_still_classified_correctly(self) -> None:
        """X domains are still filtered out correctly."""
        assert classify_url_detailed("https://x.com/user/status/123") == URL_CATEGORY_X_STATUS
        assert classify_url_detailed("https://twitter.com/user/status/123/photo/1") == URL_CATEGORY_X_MEDIA
        assert classify_url_detailed("https://t.co/abc123") == URL_CATEGORY_X_STATUS


class TestCountUrlsByCategory:
    """Tests for URL counting by category."""

    def test_counts_by_category(self) -> None:
        """URLs are counted by their category."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Links",
                    urls=[
                        "https://jstor.org/stable/12345",  # academic
                        "https://amazon.com/dp/123",  # publisher
                        "https://example.com/article",  # generic external
                        "https://x.com/user/status/123",  # x status
                        "https://twitter.com/user/status/456/photo/1",  # x media
                    ],
                )
            ],
        )

        counts = count_urls_by_category(thread)

        assert counts[URL_CATEGORY_ACADEMIC] == 1
        assert counts[URL_CATEGORY_PUBLISHER] == 1
        assert counts[URL_CATEGORY_GENERIC_EXTERNAL] == 1
        assert counts[URL_CATEGORY_X_STATUS] == 1
        assert counts[URL_CATEGORY_X_MEDIA] == 1


class TestCountExternalUrls:
    """Tests for external URL counting."""

    def test_no_urls(self) -> None:
        """Thread with no URLs has 0 external URLs."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Hello world",
                    urls=[],
                )
            ],
        )

        assert count_external_urls(thread) == 0

    def test_only_x_urls(self) -> None:
        """Thread with only X URLs has 0 external URLs."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Check this",
                    urls=["https://x.com/user/status/123/photo/1"],
                )
            ],
        )

        assert count_external_urls(thread) == 0

    def test_external_url_counted(self) -> None:
        """External URLs are counted correctly."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Article",
                    urls=["https://example.com/article"],
                )
            ],
        )

        assert count_external_urls(thread) == 1

    def test_mixed_urls(self) -> None:
        """Mixed URLs count only external ones."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Links",
                    urls=[
                        "https://example.com/article",  # external
                        "https://x.com/user/status/123",  # x status
                        "https://x.com/user/status/456/photo/1",  # x media
                    ],
                )
            ],
        )

        assert count_external_urls(thread) == 1


class TestHasMedia:
    """Tests for media detection."""

    def test_no_media(self) -> None:
        """Thread without media returns False."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Text only",
                    has_media=False,
                )
            ],
        )

        assert has_media(thread) is False

    def test_has_media(self) -> None:
        """Thread with media returns True."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="With image",
                    has_media=True,
                )
            ],
        )

        assert has_media(thread) is True


class TestHasQuotedTweet:
    """Tests for quoted tweet detection."""

    def test_no_quote(self) -> None:
        """Thread without quotes returns False."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Original",
                    is_quote_tweet=False,
                )
            ],
        )

        assert has_quoted_tweet(thread) is False

    def test_has_quote(self) -> None:
        """Thread with quote returns True."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Quoted",
                    is_quote_tweet=True,
                    quoted_tweet_id="quoted_123",
                )
            ],
        )

        assert has_quoted_tweet(thread) is True


class TestExtractThreadSignals:
    """Tests for signal extraction."""

    def test_basic_signals(self) -> None:
        """Extract basic signals from thread."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Check out this book about history",
                    urls=["https://example.com/article"],
                    has_media=False,
                    is_quote_tweet=False,
                )
            ],
        )

        signals = extract_thread_signals(thread, ["book", "reading", "history"])

        assert signals["tweet_count"] == 1
        assert signals["external_url_count"] == 1
        assert signals["has_media"] is False
        assert signals["cue_word_count"] == 2  # "book" and "history"

    def test_multi_tweet_thread(self) -> None:
        """Detect multi-tweet thread."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="First",
                ),
                RawTweet(
                    tweet_id="2",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 5, 0, tzinfo=timezone.utc),
                    full_text="Second",
                ),
            ],
        )

        signals = extract_thread_signals(thread, [])

        assert signals["is_multi_tweet"] is True

    def test_retweet_detection(self) -> None:
        """Detect retweet-only tweets."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="RT @otheruser Original tweet",
                )
            ],
        )

        signals = extract_thread_signals(thread, [])

        assert signals["retweet_only_count"] == 1

    def test_reference_rich_retweet_detection(self) -> None:
        """Detect reference-rich retweets that should get partial credit."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="RT @otheruser Check out this book https://example.com/article",
                    urls=["https://example.com/article"],
                )
            ],
        )

        signals = extract_thread_signals(thread, ["book"])

        # Should count as reference-rich, not pure RT
        assert signals["reference_rich_retweet_count"] == 1
        assert signals["retweet_only_count"] == 0

    def test_low_info_reply_detection(self) -> None:
        """Detect low-information replies."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Nice!",
                    is_reply=True,
                )
            ],
        )

        signals = extract_thread_signals(thread, [])

        assert signals["low_info_reply_count"] == 1

    def test_reply_with_external_link_not_low_info(self) -> None:
        """Replies with external links should not be counted as low-info."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="See https://example.com/article",
                    is_reply=True,
                    urls=["https://example.com/article"],
                )
            ],
        )

        signals = extract_thread_signals(thread, [])

        # Should NOT count as low-info because it has external URL
        assert signals["low_info_reply_count"] == 0

    def test_reply_with_cue_words_not_low_info(self) -> None:
        """Replies with cue words should not be counted as low-info."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Great book!",
                    is_reply=True,
                )
            ],
        )

        signals = extract_thread_signals(thread, ["book"])

        # Should NOT count as low-info because it has cue words
        assert signals["low_info_reply_count"] == 0


class TestScoreThreadCandidate:
    """Tests for thread scoring and candidacy."""

    def test_thread_with_external_url_is_candidate(self) -> None:
        """Thread with external URL should be a candidate."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Check out this article",
                    urls=["https://example.com/article"],
                )
            ],
        )

        decision = score_thread_candidate(thread, [], score_threshold=1.0)

        assert decision.is_candidate is True
        assert decision.score > 0
        assert "has_external_url:generic:1" in decision.reasons

    def test_thread_with_media_is_candidate(self) -> None:
        """Thread with media should be a candidate."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Screenshot of document",
                    has_media=True,
                )
            ],
        )

        decision = score_thread_candidate(thread, [], score_threshold=1.0)

        assert decision.is_candidate is True
        assert "has_media" in decision.reasons

    def test_cue_words_contribute_positively(self) -> None:
        """Cue words should increase score."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Reading a great book about history",
                )
            ],
        )

        decision = score_thread_candidate(thread, ["book", "reading", "history"])

        assert decision.score > 0
        # Should have some form of cue word indication in reasons
        assert any("cue" in r.lower() or "reference" in r.lower() for r in decision.reasons)

    def test_retweet_only_is_depriotitized(self) -> None:
        """Retweet-only content should have lower score."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="RT @otheruser Check this out",
                )
            ],
        )

        decision = score_thread_candidate(thread, [], score_threshold=0.0)

        # Should have the retweet reason recorded
        assert "retweet_only:1" in decision.reasons

    def test_below_threshold_is_rejected(self) -> None:
        """Threads below threshold should not be candidates."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Just saying hi",  # No value signals
                    urls=[],
                    has_media=False,
                )
            ],
        )

        decision = score_thread_candidate(thread, [], score_threshold=3.0)

        assert decision.is_candidate is False
        assert "below_threshold" in decision.reasons
        assert decision.notes is not None

    def test_quoted_tweet_contributes(self) -> None:
        """Quoted tweets should contribute positively."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Interesting point",
                    is_quote_tweet=True,
                    quoted_tweet_id="quoted_123",
                )
            ],
        )

        decision = score_thread_candidate(thread, [], score_threshold=0.5)

        assert decision.is_candidate is True
        assert "has_quoted_tweet" in decision.reasons

    def test_academic_url_gets_higher_score(self) -> None:
        """Academic URLs should score higher than generic external URLs."""
        academic_thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Research paper",
                    urls=["https://jstor.org/stable/12345"],
                )
            ],
        )

        generic_thread = ExpandedThread(
            root_conversation_id="conv2",
            root_tweet_id="2",
            tweets=[
                RawTweet(
                    tweet_id="2",
                    conversation_id="conv2",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Blog post",
                    urls=["https://example.com/article"],
                )
            ],
        )

        academic_decision = score_thread_candidate(academic_thread, [])
        generic_decision = score_thread_candidate(generic_thread, [])

        # Academic should score higher (3.0 per URL vs 2.0 per URL)
        assert academic_decision.score > generic_decision.score
        assert "has_external_url:academic:1" in academic_decision.reasons
        assert "has_external_url:generic:1" in generic_decision.reasons

    def test_multi_tweet_thread_stronger_score(self) -> None:
        """Multi-tweet threads should get stronger positive score."""
        multi_thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="First tweet",
                ),
                RawTweet(
                    tweet_id="2",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 5, 0, tzinfo=timezone.utc),
                    full_text="Second tweet",
                ),
            ],
        )

        single_thread = ExpandedThread(
            root_conversation_id="conv2",
            root_tweet_id="3",
            tweets=[
                RawTweet(
                    tweet_id="3",
                    conversation_id="conv2",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Single tweet",
                )
            ],
        )

        multi_decision = score_thread_candidate(multi_thread, [])
        single_decision = score_thread_candidate(single_thread, [])

        # Multi-tweet should score higher (1.5 vs 0)
        assert multi_decision.score > single_decision.score
        assert "multi_tweet_thread:2" in multi_decision.reasons

    def test_book_threads_cue_words_become_candidate(self) -> None:
        """Thread with 'book threads' style cue words should become candidate."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Some book threads on history I've been reading",
                )
            ],
        )

        decision = score_thread_candidate(thread, ["book", "reading", "history", "thread"])

        # Should be a candidate or at least near-threshold with multiple cue words
        assert decision.score >= 1.5  # 4 cue words * 0.75 = 3.0 before cap

    def test_bare_external_link_reply_becomes_candidate(self) -> None:
        """Bare external link reply should become candidate."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="https://jstor.org/stable/12345",  # Short text with external link
                    urls=["https://jstor.org/stable/12345"],
                    is_reply=True,
                )
            ],
        )

        decision = score_thread_candidate(thread, [])

        # Should be candidate due to bare external link (+1.0) + academic URL (+3.0)
        assert decision.is_candidate is True
        assert "bare_external_link_reply:1" in decision.reasons
        assert "has_external_url:academic:1" in decision.reasons

    def test_retweet_with_external_link_not_crushed(self) -> None:
        """Retweet with external academic/book link should not be crushed."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="RT @otheruser Important research https://jstor.org/stable/12345",
                    urls=["https://jstor.org/stable/12345"],
                )
            ],
        )

        decision = score_thread_candidate(thread, [])

        # Should still be positive because academic URL (+3.0) outweighs RT penalty (-0.75)
        assert decision.score > 1.0
        assert "retweet_only_but_reference_rich:1" in decision.reasons

    def test_internal_x_links_not_counted_as_external(self) -> None:
        """Internal X photo/status links should not count as external references."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Check these links",
                    urls=[
                        "https://x.com/user/status/123/photo/1",  # x_media
                        "https://twitter.com/user/status/456",  # x_status
                        "https://t.co/abc123",  # x_status
                    ],
                )
            ],
        )

        decision = score_thread_candidate(thread, [])

        # Should have 0 external URLs
        assert "has_external_url:generic" not in str(decision.reasons)
        # Photo links are x_media (0), status links are x_status (2 * 0.25 = 0.5)
        assert decision.score < 1.0
        assert decision.score > 0  # Should get some points from x_status links

    def test_quoted_tweet_plus_external_url_combo_boost(self) -> None:
        """Quoted tweet + external URL combination should get meaningful boost."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Important context",
                    urls=["https://example.com/article"],
                    is_quote_tweet=True,
                    quoted_tweet_id="quoted_123",
                )
            ],
        )

        decision = score_thread_candidate(thread, [])

        # Should have combo bonus
        assert "combo:quoted_tweet+external_url" in decision.reasons
        # Score should be: 2.0 (external) + 1.5 (quoted) + 0.5 (combo) = 4.0
        assert decision.score >= 3.5

    def test_low_info_reply_without_signals_rejected(self) -> None:
        """Low-information reply without useful signals should be rejected."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Thanks!",  # Short, no URLs, no cue words
                    is_reply=True,
                )
            ],
        )

        decision = score_thread_candidate(thread, ["book", "article"], score_threshold=1.0)

        # Should be rejected
        assert decision.is_candidate is False
        assert "low_information_reply_without_reference_signals:1" in decision.reasons


class TestStrongCueWordScoring:
    """Tests for tiered cue word scoring (Prompt 4.2 tuning)."""

    def test_book_thread_combo_gets_strong_boost(self) -> None:
        """'book thread' language should get combo bonus + strong cue weight."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Some book thread content about reading",
                )
            ],
        )

        decision = score_thread_candidate(thread, [])

        # Should have strong reference cues
        assert "contains_strong_reference_cues" in str(decision.reasons)
        # Score should be: 1.25 (book) + 1.25 (thread) = 2.5+ (higher with reading cue)
        assert decision.score >= 2.0
        assert decision.is_candidate is True

    def test_chapter_translate_combo(self) -> None:
        """'chapter translate' pattern should get combo bonus."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="New chapter translate available for this volume",
                )
            ],
        )

        decision = score_thread_candidate(thread, [])

        # Should have chapter_translate combo
        assert "combo:chapter_translate" in decision.reasons
        # Strong cues: chapter (1.25), translate (1.25), volume (1.25)
        assert decision.score >= 3.0

    def test_history_vol_pages_combo(self) -> None:
        """'history vol pages' pattern should get combo bonus."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="This history vol has 500 pages of research",
                )
            ],
        )

        decision = score_thread_candidate(thread, [])

        # Should have history_vol combo
        assert "combo:history_vol" in decision.reasons or "combo:history_pages" in decision.reasons
        # Should be a candidate
        assert decision.is_candidate is True

    def test_legal_document_combo(self) -> None:
        """'legal document' pattern should get combo bonus."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="This legal document shows the case details",
                )
            ],
        )

        decision = score_thread_candidate(thread, [])

        assert "combo:legal_document" in decision.reasons
        assert decision.is_candidate is True


class TestMultiTweetAnalyticalThreadScoring:
    """Tests for improved multi-tweet analytical thread handling (Prompt 4.2)."""

    def test_long_thread_gets_higher_bonus(self) -> None:
        """3+ tweet thread should get +2.0 bonus vs +1.5 for 2-tweet."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="First tweet with book discussion",
                ),
                RawTweet(
                    tweet_id="2",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 1, 0, tzinfo=timezone.utc),
                    full_text="Second tweet adding more analysis",
                ),
                RawTweet(
                    tweet_id="3",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 2, 0, tzinfo=timezone.utc),
                    full_text="Third tweet with conclusion",
                ),
            ],
        )

        decision = score_thread_candidate(thread, [])

        # Should have long thread bonus
        assert "multi_tweet_substantive_thread:3" in decision.reasons
        # Score should include +2.0 for long thread + substantive content bonus
        assert decision.score >= 2.0

    def test_substantive_multi_tweet_gets_extra_bonus(self) -> None:
        """Multi-tweet thread with substantive tweets gets extra +0.5."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="This is a substantive tweet about book analysis with actual content",
                ),
                RawTweet(
                    tweet_id="2",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 1, 0, tzinfo=timezone.utc),
                    full_text="Another substantive tweet continuing the analysis thread",
                ),
            ],
        )

        decision = score_thread_candidate(thread, [])

        # Should have substantive content bonus
        assert "substantive_multi_tweet_content" in decision.reasons

    def test_multi_tweet_analytical_without_url_can_pass(self) -> None:
        """Multi-tweet analytical thread without external URL should be able to pass."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Book thread on chapter analysis and translation work",
                ),
                RawTweet(
                    tweet_id="2",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 1, 0, tzinfo=timezone.utc),
                    full_text="Continuing with more thoughts on the volume and pages",
                ),
            ],
        )

        decision = score_thread_candidate(thread, [])

        # Should be candidate based on cue words + multi-tweet bonus
        assert decision.is_candidate is True
        assert decision.score >= 3.0  # Strong cue combo + multi-tweet bonus
