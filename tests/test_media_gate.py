"""Tests for media gating logic.

Validates that media candidates are correctly scored for OCR candidacy
with conservative decisions when image features are unavailable.

Prompt 4.3: Tests updated for rescue paths and improved context signals.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.media_gate import (
    count_document_cues,
    count_ocr_candidates,
    create_media_candidate,
    extract_media_from_thread,
    gate_media_candidate,
    has_document_cues,
    has_strong_reference_context,
    has_medium_reference_context,
    score_aspect_ratio,
    collect_media_candidates,
    should_rescue_photo,
    get_ocr_approval_stats,
    STRONG_DOCUMENT_CUES,
    MEDIUM_DOCUMENT_CUES,
    ANALYTICAL_CONTEXT_CUES,
)
from app.models import CandidateDecision, ExpandedThread, MediaCandidate, RawTweet


class TestCountDocumentCues:
    """Tests for document cue counting."""

    def test_counts_multiple_cues(self) -> None:
        """Multiple document cues are counted."""
        text = "Page 45 of the book showing a legal document"
        result = count_document_cues(text)
        assert result["total_weighted"] >= 2.0
        assert "book" in result["strong_found"]
        assert "legal" in result["strong_found"]
        assert "document" in result["strong_found"]

    def test_no_cues_returns_zero(self) -> None:
        """Text without cues returns zero."""
        text = "Just a regular tweet"
        result = count_document_cues(text)
        assert result["total_weighted"] == 0
        assert result["strong_found"] == []

    def test_new_cues_recognized(self) -> None:
        """New document cues like history, chapter, vol are recognized."""
        text = "Chapter 3 of the history volume, page 45"
        result = count_document_cues(text)
        assert "chapter" in result["strong_found"]
        assert "volume" in result["strong_found"]
        assert "page" in result["strong_found"]
        assert "history" in result["medium_found"]

    def test_analytical_cues_recognized(self) -> None:
        """Analytical context cues are recognized (Prompt 4.3)."""
        text = "The expansion of ancient civilizations during the Bronze Age"
        result = count_document_cues(text)
        assert result["analytical_count"] >= 3
        assert "expansion" in result["analytical_found"]
        assert "ancient" in result["analytical_found"]
        assert "bronze" in result["analytical_found"]

    def test_tiered_weighting(self) -> None:
        """Different cue tiers have different weights."""
        # Strong cue only (book = 1.0)
        result1 = count_document_cues("Check out this book")
        # Medium cue only (history = 0.7)
        result2 = count_document_cues("This is historical")
        # Analytical cue only (ancient = 0.6)
        result3 = count_document_cues("Ancient")  # Single word to test single weight

        assert result1["total_weighted"] == 1.0
        assert result2["total_weighted"] == 0.7
        assert result3["total_weighted"] == 0.6  # Single analytical cue


class TestHasStrongReferenceContext:
    """Tests for strong reference context detection (Prompt 4.3)."""

    def test_detects_strong_context(self) -> None:
        """Strong reference context is detected."""
        assert has_strong_reference_context("Book chapter on legal documents") is True
        assert has_strong_reference_context("Page from the manuscript") is True

    def test_detects_multiple_medium_as_strong(self) -> None:
        """Multiple medium cues count as strong context."""
        assert has_strong_reference_context("Historical scan showing text") is True

    def test_analytical_combination_as_strong(self) -> None:
        """Analytical cues + total weighted can be strong."""
        assert has_strong_reference_context("Ancient DNA study of population expansion") is True

    def test_weak_context_fails(self) -> None:
        """Weak context is not strong."""
        assert has_strong_reference_context("Just a photo") is False


class TestHasMediumReferenceContext:
    """Tests for medium reference context detection (Prompt 4.3)."""

    def test_detects_medium_context(self) -> None:
        """Medium reference context is detected."""
        assert has_medium_reference_context("Screenshot of the text") is True
        assert has_medium_reference_context("Historical context") is True

    def test_any_strong_is_medium(self) -> None:
        """Any strong cue is also medium context."""
        assert has_medium_reference_context("Book excerpt") is True

    def test_analytical_can_be_medium(self) -> None:
        """Analytical context with weight can be medium."""
        assert has_medium_reference_context("Study of ancient cultures") is True


class TestHasDocumentCues:
    """Tests for document cue detection."""

    def test_detects_book_cue(self) -> None:
        """Detect 'book' in text."""
        assert has_document_cues("Check out this book") is True

    def test_detects_page_cue(self) -> None:
        """Detect 'page' in text."""
        assert has_document_cues("Page 45 of the document") is True

    def test_detects_screenshot_cue(self) -> None:
        """Detect 'screenshot' in text."""
        assert has_document_cues("Screenshot of the report") is True

    def test_no_cues_returns_false(self) -> None:
        """Text without document cues returns False."""
        assert has_document_cues("Just a regular tweet") is False

    def test_case_insensitive(self) -> None:
        """Cues are case-insensitive."""
        assert has_document_cues("Check this DOCUMENT") is True

    def test_detects_history_cue(self) -> None:
        """Detect 'history' cue (new for Peter_Nimitz style)."""
        assert has_document_cues("Important history document") is True

    def test_detects_chapter_cue(self) -> None:
        """Detect 'chapter' cue (new)."""
        assert has_document_cues("Chapter 3 discusses this") is True

    def test_detects_vol_cue(self) -> None:
        """Detect 'vol' cue (new)."""
        assert has_document_cues("See Vol. 45 for details") is True

    def test_detects_preprint_cue(self) -> None:
        """Detect 'preprint' cue (Prompt 4.3)."""
        assert has_document_cues("New preprint available") is True

    def test_detects_analytical_cues(self) -> None:
        """Detect analytical cues like 'ancient', 'expansion' (Prompt 4.3)."""
        assert has_document_cues("Ancient expansion patterns") is True
        assert has_document_cues("Bronze Age civilizations") is True


class TestScoreAspectRatio:
    """Tests for aspect ratio scoring."""

    def test_portrait_document(self) -> None:
        """Portrait documents score well."""
        score = score_aspect_ratio(800, 1200)  # 0.67 ratio
        assert score == 0.7

    def test_square_like(self) -> None:
        """Square-ish images score moderately."""
        score = score_aspect_ratio(1000, 1000)  # 1.0 ratio
        assert score == 0.6

    def test_landscape(self) -> None:
        """Landscape images score lower."""
        score = score_aspect_ratio(1600, 1000)  # 1.6 ratio
        assert score == 0.4

    def test_very_wide(self) -> None:
        """Very wide images score poorly."""
        score = score_aspect_ratio(3000, 1000)  # 3.0 ratio
        assert score == 0.2

    def test_none_dimensions(self) -> None:
        """None dimensions return neutral score."""
        score = score_aspect_ratio(None, 1000)
        assert score == 0.5


class TestCreateMediaCandidate:
    """Tests for MediaCandidate creation."""

    def test_create_photo_candidate(self) -> None:
        """Create candidate for photo media."""
        tweet = RawTweet(
            tweet_id="1",
            conversation_id="conv1",
            author_handle="user",
            created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
            full_text="Check this",
        )

        candidate = create_media_candidate(
            tweet=tweet,
            media_key="3_abc123",
            media_type="photo",
            thread_candidate_decision=None,
        )

        assert candidate.media_key == "3_abc123"
        assert candidate.media_type == "photo"
        assert candidate.owner_tweet_id == "1"
        assert candidate.should_run_ocr is False  # Not gated yet

    def test_scores_are_none_initially(self) -> None:
        """Initial scores are None until gating."""
        tweet = RawTweet(
            tweet_id="1",
            conversation_id="conv1",
            author_handle="user",
            created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
            full_text="Check this",
        )

        candidate = create_media_candidate(
            tweet=tweet,
            media_key="3_abc123",
            media_type="photo",
            thread_candidate_decision=None,
        )

        assert candidate.text_density_score is None
        assert candidate.line_regularity_score is None
        assert candidate.document_likelihood_score is None


class TestShouldRescuePhoto:
    """Tests for photo rescue logic (Prompt 4.3)."""

    def test_rescue_strong_context_near_threshold(self) -> None:
        """Photo with strong context in near-threshold thread is rescued."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )
        doc_cues = count_document_cues("Legal document page")

        should_rescue, reason = should_rescue_photo(
            candidate=candidate,
            doc_cues=doc_cues,
            has_strong_context=True,
            has_medium_context=True,
            thread_is_candidate=False,
            thread_score=1.5,  # Near threshold
            thread_tweet_count=2,
            is_long_thread=False,
            is_multi_tweet=True,
        )

        assert should_rescue is True
        assert reason == "photo_rescued_by_strong_reference_context"

    def test_rescue_moderately_promising(self) -> None:
        """Photo with strong context in moderately promising thread is rescued."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )
        doc_cues = count_document_cues("Book chapter")

        should_rescue, reason = should_rescue_photo(
            candidate=candidate,
            doc_cues=doc_cues,
            has_strong_context=True,
            has_medium_context=True,
            thread_is_candidate=False,
            thread_score=0.8,  # Moderately promising
            thread_tweet_count=1,
            is_long_thread=False,
            is_multi_tweet=False,
        )

        assert should_rescue is True
        assert reason == "photo_rescued_by_strong_reference_context"

    def test_rescue_long_thread_with_cues(self) -> None:
        """Photo in long thread with document cues is rescued."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )
        # Need medium context (not strong) to test long thread rescue specifically
        doc_cues = count_document_cues("Historical screenshot")  # 2 medium cues

        should_rescue, reason = should_rescue_photo(
            candidate=candidate,
            doc_cues=doc_cues,
            has_strong_context=False,  # Not strong context
            has_medium_context=True,
            thread_is_candidate=False,
            thread_score=0.5,
            thread_tweet_count=4,  # Long thread
            is_long_thread=True,
            is_multi_tweet=True,
        )

        assert should_rescue is True
        assert reason == "photo_rescued_by_multi_tweet_document_thread"

    def test_rescue_book_chapter_context(self) -> None:
        """Photo with book/chapter context is rescued."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )
        doc_cues = count_document_cues("Book chapter and page")

        should_rescue, reason = should_rescue_photo(
            candidate=candidate,
            doc_cues=doc_cues,
            has_strong_context=True,
            has_medium_context=True,
            thread_is_candidate=False,
            thread_score=0.3,
            thread_tweet_count=1,
            is_long_thread=False,
            is_multi_tweet=False,
        )

        assert should_rescue is True
        assert reason == "photo_rescued_by_book_or_chapter_context"

    def test_rescue_history_volume_context(self) -> None:
        """Photo with history/volume context is rescued."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )
        doc_cues = count_document_cues("History volume page 45")

        should_rescue, reason = should_rescue_photo(
            candidate=candidate,
            doc_cues=doc_cues,
            has_strong_context=True,
            has_medium_context=True,
            thread_is_candidate=False,
            thread_score=0.4,
            thread_tweet_count=1,
            is_long_thread=False,
            is_multi_tweet=False,
        )

        assert should_rescue is True
        assert reason == "photo_rescued_by_history_or_volume_context"

    def test_rescue_analytical_context(self) -> None:
        """Photo with analytical context and decent thread score is rescued."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )
        doc_cues = count_document_cues("Ancient expansion of populations in Bronze Age")

        should_rescue, reason = should_rescue_photo(
            candidate=candidate,
            doc_cues=doc_cues,
            has_strong_context=True,
            has_medium_context=True,
            thread_is_candidate=False,
            thread_score=0.75,  # Must meet threshold for analytical rescue
            thread_tweet_count=1,
            is_long_thread=False,
            is_multi_tweet=False,
        )

        assert should_rescue is True
        assert reason == "photo_rescued_by_analytical_context"

    def test_no_rescue_for_weak_context(self) -> None:
        """Photo without strong context is not rescued."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )
        doc_cues = count_document_cues("Just a fun photo")

        should_rescue, reason = should_rescue_photo(
            candidate=candidate,
            doc_cues=doc_cues,
            has_strong_context=False,
            has_medium_context=False,
            thread_is_candidate=False,
            thread_score=0.3,
            thread_tweet_count=1,
            is_long_thread=False,
            is_multi_tweet=False,
        )

        assert should_rescue is False
        assert reason is None

    def test_no_rescue_for_candidate_thread(self) -> None:
        """Photos in candidate threads don't need rescue."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )
        doc_cues = count_document_cues("Book page")

        should_rescue, reason = should_rescue_photo(
            candidate=candidate,
            doc_cues=doc_cues,
            has_strong_context=True,
            has_medium_context=True,
            thread_is_candidate=True,  # Already candidate
            thread_score=2.5,
            thread_tweet_count=1,
            is_long_thread=False,
            is_multi_tweet=False,
        )

        assert should_rescue is False
        assert reason is None

    def test_no_rescue_for_non_photo(self) -> None:
        """Non-photo media is not rescued."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="7_xyz789",
            media_type="video",
        )
        doc_cues = count_document_cues("Book page")

        should_rescue, reason = should_rescue_photo(
            candidate=candidate,
            doc_cues=doc_cues,
            has_strong_context=True,
            has_medium_context=True,
            thread_is_candidate=False,
            thread_score=1.5,
            thread_tweet_count=1,
            is_long_thread=False,
            is_multi_tweet=False,
        )

        assert should_rescue is False
        assert reason is None


class TestGateMediaCandidate:
    """Tests for media gating logic."""

    def test_photo_in_candidate_thread(self) -> None:
        """Photo in candidate thread should be flagged for OCR."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )

        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="Check out this book",
            thread_is_candidate=True,
        )

        assert gated.should_run_ocr is True
        assert "media_type:photo" in gated.decision_reasons
        assert "thread_is_candidate" in gated.decision_reasons

    def test_non_photo_rejected(self) -> None:
        """Non-photo media should not get OCR."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="7_xyz789",
            media_type="video",
        )

        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="Video content",
            thread_is_candidate=True,
        )

        assert gated.should_run_ocr is False
        assert "non_photo_media" in gated.decision_reasons

    def test_document_cues_help(self) -> None:
        """Document cues in text help approval."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )

        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="Page from the report",
            thread_is_candidate=True,
        )

        assert gated.should_run_ocr is True
        # Should have document cues mentioned in reasons
        assert any("reference_cues" in r or "document" in r for r in gated.decision_reasons)

    def test_non_candidate_thread_needs_strong_signals(self) -> None:
        """Non-candidate thread needs strong signals for OCR."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )

        # Without strong signals
        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="Just a photo",
            thread_is_candidate=False,
        )

        assert gated.should_run_ocr is False

    def test_conservative_scores_when_no_features(self) -> None:
        """When no image features, scores should be conservative."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )

        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="A simple photo",  # Use text without strong document cues
            thread_is_candidate=True,
        )

        # Should set conservative estimates when no strong cues
        assert gated.text_density_score is not None
        assert gated.text_density_score <= 0.8
        assert gated.document_likelihood_score is not None

    def test_near_threshold_thread_with_document_cues_gets_ocr(self) -> None:
        """Near-threshold thread with document cues can get OCR approved."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )

        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="Screenshot of legal document page 45",
            thread_is_candidate=False,
            thread_score=1.5,  # Near threshold
        )

        assert gated.should_run_ocr is True
        # Should have rescue reason
        assert any("rescued" in r for r in gated.decision_reasons)

    def test_near_threshold_without_cues_rejected(self) -> None:
        """Near-threshold thread without document cues still rejected."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )

        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="Just a fun photo",  # No document cues
            thread_is_candidate=False,
            thread_score=1.5,  # Near threshold but no cues
        )

        assert gated.should_run_ocr is False

    def test_strong_document_cues_overcome_non_candidate(self) -> None:
        """Strong document cues (3+) can overcome non-candidate status."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )

        # Use thesis, dissertation, preprint - strong cues that don't trigger book/chapter rescue
        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="Thesis dissertation preprint on the topic",  # 3 strong cues
            thread_is_candidate=False,
            thread_score=0.2,  # Well below threshold
        )

        assert gated.should_run_ocr is True
        assert "photo_with_strong_standalone_document_signals" in gated.decision_reasons

    def test_moderate_document_cues_with_aspect_ratio(self) -> None:
        """Moderate document cues + reasonable aspect ratio can approve OCR."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
            width=800,  # Portrait-ish
            height=1200,
        )

        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="Page from book showing history",  # Multiple cues
            thread_is_candidate=False,
            thread_score=0.5,
        )

        # Should be approved due to strong document cues
        assert gated.should_run_ocr is True

    def test_diagnostic_reasons_for_borderline(self) -> None:
        """Borderline decisions should have clear diagnostic reasons."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )

        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="Screenshot of the report",
            thread_is_candidate=True,
            thread_score=2.5,
        )

        # Should have clear reasons
        assert any("media_type:photo" in r for r in gated.decision_reasons)
        assert any("thread_is_candidate" in r for r in gated.decision_reasons)

    def test_photo_rescued_by_analytical_context(self) -> None:
        """Peter_Nimitz style analytical content can rescue photos."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )

        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="The Qorros system: expansion of ancient populations",
            thread_is_candidate=False,
            thread_score=0.8,  # Moderately promising
            thread_tweet_count=1,
        )

        assert gated.should_run_ocr is True
        assert "photo_rescued_by_analytical_context" in gated.decision_reasons

    def test_rejection_reasons_clear(self) -> None:
        """Rejection reasons should be clear and actionable."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )

        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="Just a fun photo from my day",
            thread_is_candidate=False,
            thread_score=0.3,
            thread_tweet_count=1,
        )

        assert gated.should_run_ocr is False
        # Should have clear rejection reason
        assert any(
            "no_reference" in r or "too_low" in r or "no_rescue" in r
            for r in gated.decision_reasons
        )

    def test_multi_tweet_document_thread_approved(self) -> None:
        """Photo in multi-tweet document thread is approved."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )

        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="Screenshot of history",  # Medium context, not strong
            thread_is_candidate=False,
            thread_score=0.6,
            thread_tweet_count=4,  # Long thread
        )

        assert gated.should_run_ocr is True
        # Long thread + medium context gets rescued by multi_tweet_document_thread
        assert "photo_rescued_by_multi_tweet_document_thread" in gated.decision_reasons


class TestExtractMediaFromThread:
    """Tests for media extraction from threads."""

    def test_extract_photo_media(self) -> None:
        """Extract photo media from thread."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Check this book",
                    has_media=True,
                    media_keys=["3_abc123"],
                    media_types=["photo"],
                )
            ],
        )

        candidates = extract_media_from_thread(thread, None)

        assert len(candidates) == 1
        assert candidates[0].media_key == "3_abc123"
        assert candidates[0].media_type == "photo"

    def test_no_media_returns_empty(self) -> None:
        """Thread without media returns empty list."""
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

        candidates = extract_media_from_thread(thread, None)

        assert candidates == []

    def test_deduplicate_media_keys(self) -> None:
        """Same media key should not be duplicated."""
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
                    has_media=True,
                    media_keys=["3_abc123"],
                    media_types=["photo"],
                ),
                RawTweet(
                    tweet_id="2",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 5, 0, tzinfo=timezone.utc),
                    full_text="Same image again",
                    has_media=True,
                    media_keys=["3_abc123"],  # Same key
                    media_types=["photo"],
                ),
            ],
        )

        seen_keys: set[str] = set()
        candidates = extract_media_from_thread(thread, None, seen_keys)

        assert len(candidates) == 1  # Only one, not duplicated

    def test_thread_candidate_status_passed(self) -> None:
        """Thread candidate status should affect gating."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Check this book",
                    has_media=True,
                    media_keys=["3_abc123"],
                    media_types=["photo"],
                )
            ],
        )

        decision = CandidateDecision(
            target_id="1",
            target_type="thread",
            is_candidate=True,
            score=2.5,
            reasons=["has_media"],
        )

        candidates = extract_media_from_thread(thread, decision)

        assert len(candidates) == 1
        assert candidates[0].should_run_ocr is True

    def test_near_threshold_thread_can_get_ocr(self) -> None:
        """Near-threshold thread with document cues can get OCR approval."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Legal document screenshot page 45",  # Strong document context
                    has_media=True,
                    media_keys=["3_abc123"],
                    media_types=["photo"],
                )
            ],
        )

        # Thread is NOT a candidate but near threshold
        decision = CandidateDecision(
            target_id="1",
            target_type="thread",
            is_candidate=False,
            score=1.5,  # Near threshold
            reasons=["near_threshold"],
        )

        candidates = extract_media_from_thread(thread, decision)

        assert len(candidates) == 1
        assert candidates[0].should_run_ocr is True
        assert "photo_rescued_by_strong_reference_context" in candidates[0].decision_reasons

    def test_uses_combined_thread_text_for_context(self) -> None:
        """Media gating should use combined thread text for better context."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Book thread on legal history",  # Document cues in first tweet
                    has_media=True,
                    media_keys=["3_abc123"],
                    media_types=["photo"],
                ),
                RawTweet(
                    tweet_id="2",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 5, 0, tzinfo=timezone.utc),
                    full_text="Check this image",  # No cues in second tweet
                ),
            ],
        )

        decision = CandidateDecision(
            target_id="1",
            target_type="thread",
            is_candidate=True,
            score=3.0,
            reasons=["has_media"],
        )

        candidates = extract_media_from_thread(thread, decision)

        # Should still be approved because combined text has document cues
        assert candidates[0].should_run_ocr is True


class TestCollectMediaCandidates:
    """Tests for batch media collection."""

    def test_collect_from_multiple_threads(self) -> None:
        """Collect media from multiple threads."""
        thread1 = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Photo 1",
                    has_media=True,
                    media_keys=["3_abc111"],
                    media_types=["photo"],
                )
            ],
        )
        thread2 = ExpandedThread(
            root_conversation_id="conv2",
            root_tweet_id="2",
            tweets=[
                RawTweet(
                    tweet_id="2",
                    conversation_id="conv2",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Photo 2",
                    has_media=True,
                    media_keys=["3_abc222"],
                    media_types=["photo"],
                )
            ],
        )

        decision1 = CandidateDecision(
            target_id="1", target_type="thread", is_candidate=True, score=2.5, reasons=[]
        )
        decision2 = CandidateDecision(
            target_id="2", target_type="thread", is_candidate=True, score=2.5, reasons=[]
        )

        candidates = collect_media_candidates([(thread1, decision1), (thread2, decision2)])

        assert len(candidates) == 2

    def test_max_candidates_cap(self) -> None:
        """Respect max_candidates cap."""
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[
                RawTweet(
                    tweet_id="1",
                    conversation_id="conv1",
                    author_handle="user",
                    created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
                    full_text="Photos",
                    has_media=True,
                    media_keys=["3_abc1", "3_abc2", "3_abc3"],
                    media_types=["photo", "photo", "photo"],
                )
            ],
        )

        decision = CandidateDecision(
            target_id="1", target_type="thread", is_candidate=True, score=2.5, reasons=[]
        )

        candidates = collect_media_candidates([(thread, decision)], max_candidates=2)

        assert len(candidates) == 2


class TestCountOcrCandidates:
    """Tests for OCR candidate counting."""

    def test_count_approved_candidates(self) -> None:
        """Count only candidates approved for OCR."""
        candidates = [
            MediaCandidate(
                owner_tweet_id="1",
                media_key="3_abc1",
                media_type="photo",
                should_run_ocr=True,
            ),
            MediaCandidate(
                owner_tweet_id="1",
                media_key="3_abc2",
                media_type="photo",
                should_run_ocr=False,
            ),
            MediaCandidate(
                owner_tweet_id="1",
                media_key="3_abc3",
                media_type="photo",
                should_run_ocr=True,
            ),
        ]

        count = count_ocr_candidates(candidates)

        assert count == 2

    def test_empty_list_returns_zero(self) -> None:
        """Empty list returns 0."""
        assert count_ocr_candidates([]) == 0


class TestGetOcrApprovalStats:
    """Tests for OCR approval statistics."""

    def test_stats_calculation(self) -> None:
        """Statistics are calculated correctly."""
        candidates = [
            MediaCandidate(
                owner_tweet_id="1",
                media_key="3_abc1",
                media_type="photo",
                should_run_ocr=True,
                decision_reasons=["photo_rescued_by_strong_reference_context"],
            ),
            MediaCandidate(
                owner_tweet_id="1",
                media_key="3_abc2",
                media_type="photo",
                should_run_ocr=False,
                decision_reasons=["no_reference_or_document_context"],
            ),
            MediaCandidate(
                owner_tweet_id="1",
                media_key="3_abc3",
                media_type="photo",
                should_run_ocr=True,
                decision_reasons=["thread_is_candidate"],
            ),
        ]

        stats = get_ocr_approval_stats(candidates)

        assert stats["total_candidates"] == 3
        assert stats["approved_for_ocr"] == 2
        assert stats["rejected"] == 1
        assert stats["approval_rate"] == 2 / 3

    def test_empty_stats(self) -> None:
        """Empty list returns zero stats."""
        stats = get_ocr_approval_stats([])

        assert stats["total_candidates"] == 0
        assert stats["approved_for_ocr"] == 0
        assert stats["approval_rate"] == 0.0


class TestPrompt43MediaGateImprovements:
    """Tests for Prompt 4.3 media gate improvements."""

    def test_analytical_context_cues_exist(self) -> None:
        """Analytical context cues are defined."""
        assert "ancient" in ANALYTICAL_CONTEXT_CUES
        assert "expansion" in ANALYTICAL_CONTEXT_CUES
        assert "bronze" in ANALYTICAL_CONTEXT_CUES
        assert "civilization" in ANALYTICAL_CONTEXT_CUES

    def test_preprint_cue_is_strong(self) -> None:
        """Preprint is a strong document cue."""
        assert "preprint" in STRONG_DOCUMENT_CUES

    def test_history_is_medium_cue(self) -> None:
        """History is a medium document cue."""
        assert "history" in MEDIUM_DOCUMENT_CUES

    def test_photo_in_candidate_thread_gets_ocr(self) -> None:
        """Photo in candidate thread should be OCR-approved."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )

        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="Screenshot of book chapter with bibliography",
            thread_is_candidate=True,
        )

        assert gated.should_run_ocr is True
        assert "thread_is_candidate" in gated.decision_reasons

    def test_photo_rescued_by_book_context(self) -> None:
        """Photo with book context can be rescued."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )

        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="Book chapter showing legal document",
            thread_is_candidate=False,
            thread_score=0.4,
            thread_tweet_count=1,
        )

        assert gated.should_run_ocr is True
        assert "photo_rescued_by_book_or_chapter_context" in gated.decision_reasons

    def test_photo_rescued_by_history_context(self) -> None:
        """Photo with history/volume context can be rescued."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )

        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="History volume page 45",
            thread_is_candidate=False,
            thread_score=0.4,
            thread_tweet_count=1,
        )

        assert gated.should_run_ocr is True
        assert "photo_rescued_by_history_or_volume_context" in gated.decision_reasons

    def test_photo_rescued_in_long_thread(self) -> None:
        """Photo in long analytical thread can be rescued."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )

        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="Historical text analysis",  # Medium context (history), not strong
            thread_is_candidate=False,
            thread_score=0.4,  # Lower score so not rescued by strong_reference_context
            thread_tweet_count=4,  # Long thread
        )

        assert gated.should_run_ocr is True
        assert "photo_rescued_by_multi_tweet_document_thread" in gated.decision_reasons

    def test_peter_nimitz_style_content(self) -> None:
        """Peter_Nimitz style analytical content can rescue photos."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )

        # Example from actual Peter_Nimitz tweet - needs more analytical cues to meet threshold
        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="Ancient expansion of Bronze Age civilizations and populations",
            thread_is_candidate=False,
            thread_score=0.8,  # Moderately promising
            thread_tweet_count=1,
        )

        assert gated.should_run_ocr is True
        assert "photo_rescued_by_analytical_context" in gated.decision_reasons

    def test_real_failure_case_system_expansion_rescued(self) -> None:
        """Real failure case: system + expansion cues with thread_score 0.75 should be rescued."""
        candidate = MediaCandidate(
            owner_tweet_id="2033747497764479188",
            media_key="3_2012224552315629570",
            media_type="photo",
        )

        # Exact text from the failed case
        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="The Qorros system: What led to the expansion of lowland East Cushites across all of East Africa.",
            thread_is_candidate=False,
            thread_score=0.75,  # Exact score from real run
            thread_tweet_count=1,
        )

        assert gated.should_run_ocr is True
        assert "photo_rescued_by_analytical_context" in gated.decision_reasons
        # Verify the analytical cues are detected
        assert "tweet_has_analytical_cues:system,expansion" in gated.decision_reasons

    def test_weak_photo_still_rejected(self) -> None:
        """Photo without document context should still be rejected."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )

        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="Just a fun photo from my day",
            thread_is_candidate=False,
            thread_score=0.5,
            thread_tweet_count=1,
        )

        assert gated.should_run_ocr is False

    def test_non_photo_still_rejected(self) -> None:
        """Non-photo media is still rejected."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="7_xyz789",
            media_type="video",
        )

        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="Video of book",
            thread_is_candidate=True,
        )

        assert gated.should_run_ocr is False
        assert "non_photo_media" in gated.decision_reasons

    def test_document_cues_tiered_counting(self) -> None:
        """Document cues should be counted by tier (strong/medium/context/analytical)."""
        result = count_document_cues("Book chapter page with historical document and ancient civilization")

        # Should find strong cues (book, chapter, page, document)
        assert result["strong_count"] >= 3
        # Should find medium cues (historical - page is strong!)
        assert result["medium_count"] >= 1
        # Should find analytical cues (ancient, civilization)
        assert result["analytical_count"] >= 2
        # Should have weighted score
        assert result["total_weighted"] > 4.0

    def test_diagnostic_reasons_show_thread_score(self) -> None:
        """Decision reasons should show thread score."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )

        gated = gate_media_candidate(
            candidate=candidate,
            tweet_text="Legal manuscript",
            thread_is_candidate=False,
            thread_score=0.85,
        )

        # Should mention thread score
        assert any("thread_score:" in r for r in gated.decision_reasons)
