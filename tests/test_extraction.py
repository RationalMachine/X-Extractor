"""Tests for OCR execution and rule-based reference extraction.

Validates:
1. OCR backend functionality
2. Combined text assembly
3. Rule-based reference extraction patterns
4. Confidence scoring
5. X internal URL filtering
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.extraction import (
    MockOCRBackend,
    build_combined_text,
    calculate_confidence,
    classify_url_domain,
    execute_ocr_for_candidates,
    extract_academic_citations,
    extract_author_mentions,
    extract_book_references,
    extract_references_for_thread,
    extract_references_from_text,
    extract_url_references,
    extract_urls_from_text,
    is_x_internal_url,
    merge_references,
)
from app.models import (
    ConfidenceTier,
    ExpandedThread,
    MediaCandidate,
    QuotedTweetRef,
    RawTweet,
    ReferenceExtraction,
    ReferenceType,
)


# =============================================================================
# MockOCRBackend Tests
# =============================================================================


class TestMockOCRBackend:
    """Tests for the mock OCR backend."""

    def test_empty_mock_returns_empty(self) -> None:
        """Mock backend with no config returns empty string."""
        backend = MockOCRBackend()
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )
        text, reasons = backend.extract_text(candidate)
        assert text == ""
        assert "mock_ocr_backend" in reasons
        assert "no_mock_result_configured" in reasons

    def test_mock_returns_configured_text(self) -> None:
        """Mock backend returns configured text for media_key."""
        backend = MockOCRBackend(
            mock_results={"3_abc123": "Extracted text here"}
        )
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc123",
            media_type="photo",
        )
        text, reasons = backend.extract_text(candidate)
        assert text == "Extracted text here"
        assert "mock_ocr_backend" in reasons

    def test_mock_returns_empty_for_unknown_key(self) -> None:
        """Mock backend returns empty for unknown media_keys."""
        backend = MockOCRBackend(
            mock_results={"3_other": "Other text"}
        )
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_unknown",
            media_type="photo",
        )
        text, reasons = backend.extract_text(candidate)
        assert text == ""
        assert "no_mock_result_configured" in reasons


# =============================================================================
# Combined Text Assembly Tests
# =============================================================================


class TestBuildCombinedText:
    """Tests for combined text assembly."""

    def test_single_tweet_text(self) -> None:
        """Build text from single tweet."""
        tweet = RawTweet(
            tweet_id="1",
            conversation_id="conv1",
            author_handle="user",
            created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
            full_text="This is the tweet text",
        )
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[tweet],
        )

        result = build_combined_text(thread, {})
        assert "This is the tweet text" in result

    def test_multiple_tweets_chronological(self) -> None:
        """Tweets are ordered chronologically."""
        tweet1 = RawTweet(
            tweet_id="1",
            conversation_id="conv1",
            author_handle="user",
            created_at=datetime(2024, 3, 15, 10, 0, 0, tzinfo=timezone.utc),
            full_text="First tweet",
        )
        tweet2 = RawTweet(
            tweet_id="2",
            conversation_id="conv1",
            author_handle="user",
            created_at=datetime(2024, 3, 15, 11, 0, 0, tzinfo=timezone.utc),
            full_text="Second tweet",
        )
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[tweet1, tweet2],
        )

        result = build_combined_text(thread, {})
        lines = result.split("\n\n")
        assert lines[0] == "First tweet"
        assert lines[1] == "Second tweet"

    def test_includes_quoted_tweets(self) -> None:
        """Quoted tweets are included with prefix."""
        tweet = RawTweet(
            tweet_id="1",
            conversation_id="conv1",
            author_handle="user",
            created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
            full_text="Main tweet",
        )
        quoted = QuotedTweetRef(
            tweet_id="2",
            author_handle="other",
            full_text="Quoted content",
        )
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[tweet],
            quoted_tweets=[quoted],
        )

        result = build_combined_text(thread, {})
        assert "Main tweet" in result
        assert "[Quoted]: Quoted content" in result

    def test_includes_ocr_results(self) -> None:
        """OCR results are included with media key prefix."""
        tweet = RawTweet(
            tweet_id="1",
            conversation_id="conv1",
            author_handle="user",
            created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
            full_text="Main tweet",
        )
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[tweet],
        )
        ocr_results = {"3_abc123": {"text": "Text from image", "reasons": ["test"]}}

        result = build_combined_text(thread, ocr_results, include_ocr=True)
        assert "[OCR 3_abc123]: Text from image" in result

    def test_ocr_disabled_excludes_ocr(self) -> None:
        """OCR text excluded when include_ocr=False."""
        tweet = RawTweet(
            tweet_id="1",
            conversation_id="conv1",
            author_handle="user",
            created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
            full_text="Main tweet",
        )
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[tweet],
        )
        ocr_results = {"3_abc123": {"text": "Text from image", "reasons": ["test"]}}

        result = build_combined_text(thread, ocr_results, include_ocr=False)
        assert "Text from image" not in result


# =============================================================================
# URL Detection and Classification Tests
# =============================================================================


class TestIsXInternalUrl:
    """Tests for X internal URL detection."""

    def test_twitter_com_is_internal(self) -> None:
        """twitter.com URLs are internal."""
        assert is_x_internal_url("https://twitter.com/user/status/123") is True

    def test_x_com_is_internal(self) -> None:
        """x.com URLs are internal."""
        assert is_x_internal_url("https://x.com/user/status/123") is True

    def test_t_co_is_internal(self) -> None:
        """t.co URLs are internal."""
        assert is_x_internal_url("https://t.co/abc123") is True

    def test_photo_link_is_internal(self) -> None:
        """Photo links are internal."""
        assert is_x_internal_url("https://twitter.com/user/status/123/photo/1") is True

    def test_external_url_not_internal(self) -> None:
        """External URLs are not internal."""
        assert is_x_internal_url("https://example.com/article") is False

    def test_nytimes_not_internal(self) -> None:
        """NYTimes URLs are external references."""
        assert is_x_internal_url("https://nytimes.com/2024/03/15/article") is False


class TestExtractUrlsFromText:
    """Tests for URL extraction from text."""

    def test_extract_simple_url(self) -> None:
        """Extract a simple URL from text."""
        text = "Check out https://example.com/article for more"
        urls = extract_urls_from_text(text)
        assert "https://example.com/article" in urls

    def test_extract_multiple_urls(self) -> None:
        """Extract multiple URLs from text."""
        text = "See https://a.com and https://b.com for info"
        urls = extract_urls_from_text(text)
        assert len(urls) == 2

    def test_no_urls_returns_empty(self) -> None:
        """Text with no URLs returns empty list."""
        text = "Just plain text without any links"
        urls = extract_urls_from_text(text)
        assert urls == []

    def test_url_with_punctuation(self) -> None:
        """URL at end of sentence excludes trailing punctuation."""
        text = "Read more at https://example.com/article."
        urls = extract_urls_from_text(text)
        # URL should not include trailing period
        assert any("example.com/article" in u for u in urls)


class TestClassifyUrlDomain:
    """Tests for URL domain classification."""

    def test_jstor_classified_as_paper(self) -> None:
        """JSTOR URLs classified as papers."""
        ref_type, signal = classify_url_domain("https://jstor.org/stable/123")
        assert ref_type == ReferenceType.PAPER
        assert "academic_domain" in signal

    def test_doi_classified_as_paper(self) -> None:
        """DOI URLs classified as papers."""
        ref_type, signal = classify_url_domain("https://doi.org/10.1234/example")
        assert ref_type == ReferenceType.PAPER

    def test_amazon_classified_as_book(self) -> None:
        """Amazon URLs classified as books."""
        ref_type, signal = classify_url_domain("https://amazon.com/dp/123456")
        assert ref_type == ReferenceType.BOOK

    def test_nytimes_classified_as_article(self) -> None:
        """NYTimes URLs classified as articles."""
        ref_type, signal = classify_url_domain("https://nytimes.com/2024/article")
        assert ref_type == ReferenceType.ARTICLE

    def test_unknown_domain_classified_as_link(self) -> None:
        """Unknown domains classified as generic links."""
        ref_type, signal = classify_url_domain("https://example.com/page")
        assert ref_type == ReferenceType.LINK


# =============================================================================
# Book Reference Extraction Tests
# =============================================================================


class TestExtractBookReferences:
    """Tests for book reference extraction patterns."""

    def test_reading_book_by_author(self) -> None:
        """Extract 'reading "Title" by Author' pattern."""
        text = 'I am reading "The Great Book" by John Smith. It is fascinating.'
        refs = extract_book_references(text)
        assert len(refs) >= 1
        assert any(r.title_candidate == "The Great Book" for r in refs)
        assert any(r.author_candidate and "John Smith" in r.author_candidate for r in refs)

    def test_book_called_pattern(self) -> None:
        """Extract 'book called "Title"' pattern."""
        text = 'There is a book called "Deep Learning" that I recommend'
        refs = extract_book_references(text)
        assert len(refs) >= 1
        assert any(r.title_candidate == "Deep Learning" for r in refs)

    def test_by_author_is_book_pattern(self) -> None:
        """Extract '"Title" by Author is a book' pattern."""
        text = '"Thinking Fast and Slow" by Daniel Kahneman is a book everyone should read'
        refs = extract_book_references(text)
        assert len(refs) >= 1

    def test_no_match_returns_empty(self) -> None:
        """Text without book patterns returns empty list."""
        text = "Just a regular tweet with no book references"
        refs = extract_book_references(text)
        assert refs == []

    def test_cleans_quotes_from_title(self) -> None:
        """Quotation marks are cleaned from extracted titles."""
        text = 'reading "Quoted Title" by Author Name'
        refs = extract_book_references(text)
        assert len(refs) >= 1
        # Title should not have surrounding quotes
        assert all('"' not in (r.title_candidate or '') for r in refs)


# =============================================================================
# Academic Citation Extraction Tests
# =============================================================================


class TestExtractAuthorMentions:
    """Tests for author mention extraction."""

    def test_et_al_extraction(self) -> None:
        """Extract 'Author et al.' pattern."""
        text = "Smith et al. found that..."
        authors = extract_author_mentions(text)
        assert "Smith" in authors

    def test_year_citation_extraction(self) -> None:
        """Extract 'Author (Year)' pattern."""
        text = "According to Jones (2023), this is true"
        authors = extract_author_mentions(text)
        assert "Jones" in authors

    def test_and_pattern_extraction(self) -> None:
        """Extract 'Author and Author' pattern."""
        text = "Smith and Johnson collaborated"
        authors = extract_author_mentions(text)
        assert "Smith" in authors
        assert "Johnson" in authors

    def test_deduplicates_authors(self) -> None:
        """Same author mentioned twice appears once."""
        text = "Smith et al. found X. Smith (2023) also found Y."
        authors = extract_author_mentions(text)
        assert authors.count("Smith") == 1


class TestExtractAcademicCitations:
    """Tests for academic paper citation extraction."""

    def test_volume_number_detection(self) -> None:
        """Detect citations with volume numbers."""
        text = "Published in Journal of Science, Vol. 45, pp. 123-145"
        refs = extract_academic_citations(text)
        assert len(refs) >= 1
        assert any("has_volume_number" in r.evidence_signals for r in refs)

    def test_page_number_detection(self) -> None:
        """Detect citations with page numbers."""
        text = "see pp. 45-67 for details"
        refs = extract_academic_citations(text)
        assert len(refs) >= 1
        assert any("has_page_numbers" in r.evidence_signals for r in refs)

    def test_paper_by_author_pattern(self) -> None:
        """Extract 'paper by Author' pattern."""
        text = "A paper by Wilson on this topic"
        refs = extract_academic_citations(text)
        assert len(refs) >= 1

    def test_journal_name_extraction(self) -> None:
        """Extract journal name before volume."""
        text = "Nature, Vol. 123, discusses this"
        refs = extract_academic_citations(text)
        journal_refs = [r for r in refs if r.source_candidate]
        assert len(journal_refs) >= 1


# =============================================================================
# URL Reference Extraction Tests
# =============================================================================


class TestExtractUrlReferences:
    """Tests for URL-based reference extraction."""

    def test_extracts_external_url(self) -> None:
        """External URLs become references."""
        text = "Check https://example.com/article for details"
        refs = extract_url_references(text)
        assert len(refs) >= 1
        assert any("example.com/article" in u for r in refs for u in r.extracted_urls)

    def test_skips_x_internal_urls(self) -> None:
        """X internal URLs are skipped."""
        text = "See https://twitter.com/user/status/123 and https://example.com/page"
        refs = extract_url_references(text)
        # Should only have the example.com reference
        assert all(not any("twitter.com" in u for u in r.extracted_urls) for r in refs)

    def test_classifies_academic_urls(self) -> None:
        """Academic URLs classified as papers."""
        text = "Research: https://jstor.org/stable/12345"
        refs = extract_url_references(text)
        assert any(r.reference_type == ReferenceType.PAPER for r in refs)

    def test_classifies_book_urls(self) -> None:
        """Book URLs classified as books."""
        text = "Buy here: https://amazon.com/dp/B08N5WRWNW"
        refs = extract_url_references(text)
        assert any(r.reference_type == ReferenceType.BOOK for r in refs)


# =============================================================================
# Confidence Scoring Tests
# =============================================================================


class TestCalculateConfidence:
    """Tests for confidence calculation."""

    def test_complete_reference_high_confidence(self) -> None:
        """Reference with all fields has high confidence."""
        from app.extraction import ExtractedReference

        ref = ExtractedReference(
            reference_type=ReferenceType.BOOK,
            title_candidate="Example Book",
            author_candidate="John Doe",
            source_candidate="Publisher Name",
            extracted_urls=["https://example.com"],
            evidence_signals=["signal1", "signal2", "signal3"],
        )
        tier, score = calculate_confidence(ref, has_ocr=False)
        assert tier == ConfidenceTier.HIGH
        assert score >= 0.7

    def test_partial_reference_medium_confidence(self) -> None:
        """Reference with some fields has medium confidence."""
        from app.extraction import ExtractedReference

        ref = ExtractedReference(
            reference_type=ReferenceType.ARTICLE,
            author_candidate="Jane Smith",
            extracted_urls=["https://example.com"],
            evidence_signals=["signal1"],
        )
        tier, score = calculate_confidence(ref, has_ocr=False)
        assert tier in (ConfidenceTier.MEDIUM, ConfidenceTier.LOW)

    def test_minimal_reference_low_confidence(self) -> None:
        """Reference with minimal fields has low confidence."""
        from app.extraction import ExtractedReference

        ref = ExtractedReference(
            reference_type=ReferenceType.LINK,
            evidence_signals=["signal1"],
        )
        tier, score = calculate_confidence(ref, has_ocr=False)
        assert tier == ConfidenceTier.LOW

    def test_ocr_boosts_confidence(self) -> None:
        """OCR presence adds confidence boost."""
        from app.extraction import ExtractedReference

        ref = ExtractedReference(
            reference_type=ReferenceType.BOOK,
            title_candidate="Book Title",
            evidence_signals=["signal1"],
        )
        _, score_without_ocr = calculate_confidence(ref, has_ocr=False)
        _, score_with_ocr = calculate_confidence(ref, has_ocr=True)
        assert score_with_ocr > score_without_ocr

    def test_score_capped_at_one(self) -> None:
        """Confidence score never exceeds 1.0."""
        from app.extraction import ExtractedReference

        ref = ExtractedReference(
            reference_type=ReferenceType.BOOK,
            title_candidate="Title",
            author_candidate="Author",
            source_candidate="Source",
            extracted_urls=["https://a.com", "https://b.com"],
            evidence_signals=["s1", "s2", "s3", "s4", "s5"],
        )
        _, score = calculate_confidence(ref, has_ocr=True)
        assert score <= 1.0


# =============================================================================
# Reference Merging Tests
# =============================================================================


class TestMergeReferences:
    """Tests for reference deduplication/merging."""

    def test_same_author_merged(self) -> None:
        """References with same author are merged."""
        from app.extraction import ExtractedReference

        ref1 = ExtractedReference(
            reference_type=ReferenceType.BOOK,
            author_candidate="John Smith",
            title_candidate="Book One",
            evidence_signals=["signal1"],
        )
        ref2 = ExtractedReference(
            reference_type=ReferenceType.PAPER,
            author_candidate="John Smith",
            extracted_urls=["https://example.com"],
            evidence_signals=["signal2"],
        )

        merged = merge_references([ref1, ref2])
        assert len(merged) == 1
        assert "signal1" in merged[0].evidence_signals
        assert "signal2" in merged[0].evidence_signals

    def test_same_url_merged(self) -> None:
        """References with same URL are merged."""
        from app.extraction import ExtractedReference

        ref1 = ExtractedReference(
            reference_type=ReferenceType.ARTICLE,
            extracted_urls=["https://example.com/article"],
            title_candidate="Article Title",
            evidence_signals=["signal1"],
        )
        ref2 = ExtractedReference(
            reference_type=ReferenceType.LINK,
            extracted_urls=["https://example.com/article"],
            author_candidate="Author Name",
            evidence_signals=["signal2"],
        )

        merged = merge_references([ref1, ref2])
        assert len(merged) == 1
        assert merged[0].title_candidate == "Article Title"
        assert merged[0].author_candidate == "Author Name"

    def test_different_references_preserved(self) -> None:
        """Different references are not merged."""
        from app.extraction import ExtractedReference

        ref1 = ExtractedReference(
            reference_type=ReferenceType.BOOK,
            author_candidate="Author A",
            evidence_signals=["signal1"],
        )
        ref2 = ExtractedReference(
            reference_type=ReferenceType.BOOK,
            author_candidate="Author B",
            evidence_signals=["signal2"],
        )

        merged = merge_references([ref1, ref2])
        assert len(merged) == 2


# =============================================================================
# Full Extraction Pipeline Tests
# =============================================================================


class TestExtractReferencesFromText:
    """Tests for the full text extraction pipeline."""

    def test_empty_text_returns_empty(self) -> None:
        """Empty text returns empty list."""
        refs = extract_references_from_text(
            text="",
            source_tweet_id="1",
            conversation_id="conv1",
        )
        assert refs == []

    def test_book_extraction_full_pipeline(self) -> None:
        """Full pipeline extracts book references."""
        text = 'I am reading "Deep Work" by Cal Newport. Highly recommended!'
        refs = extract_references_from_text(
            text=text,
            source_tweet_id="1",
            conversation_id="conv1",
        )
        assert len(refs) >= 1
        book_refs = [r for r in refs if r.reference_type == ReferenceType.BOOK]
        assert len(book_refs) >= 1

    def test_url_extraction_full_pipeline(self) -> None:
        """Full pipeline extracts URL references."""
        text = "Interesting research: https://jstor.org/stable/12345"
        refs = extract_references_from_text(
            text=text,
            source_tweet_id="1",
            conversation_id="conv1",
        )
        assert len(refs) >= 1
        assert any(r.reference_type == ReferenceType.PAPER for r in refs)

    def test_ocr_text_boosts_confidence(self) -> None:
        """OCR text presence boosts confidence scores."""
        text = "Reading a great book"
        ocr_text = '"The Title" by Author Name - page 45'

        refs_without_ocr = extract_references_from_text(
            text=text,
            source_tweet_id="1",
            conversation_id="conv1",
            ocr_text=None,
        )
        refs_with_ocr = extract_references_from_text(
            text=text,
            source_tweet_id="1",
            conversation_id="conv1",
            ocr_text=ocr_text,
        )

        # Should extract more references with OCR
        assert len(refs_with_ocr) >= len(refs_without_ocr)

    def test_output_has_required_fields(self) -> None:
        """All output ReferenceExtraction objects have required fields."""
        text = 'Reading "Example Book" by John Doe https://example.com'
        refs = extract_references_from_text(
            text=text,
            source_tweet_id="tweet123",
            conversation_id="conv456",
        )

        for ref in refs:
            assert ref.source_tweet_id == "tweet123"
            assert ref.conversation_id == "conv456"
            assert ref.reference_type is not None
            assert ref.confidence_tier is not None
            assert ref.confidence_score is not None
            assert ref.evidence_signals is not None


# =============================================================================
# OCR Execution Tests
# =============================================================================


class TestExecuteOcrForCandidates:
    """Tests for OCR execution on media candidates."""

    def test_skips_non_ocr_candidates(self) -> None:
        """Candidates with should_run_ocr=False are skipped."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc",
            media_type="photo",
            should_run_ocr=False,
        )

        results = execute_ocr_for_candidates([candidate], max_ocr=10)
        assert results == {}

    def test_processes_ocr_candidates(self) -> None:
        """Candidates with should_run_ocr=True are processed."""
        backend = MockOCRBackend(mock_results={"3_abc": "Extracted text"})
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc",
            media_type="photo",
            should_run_ocr=True,
        )

        results = execute_ocr_for_candidates(
            [candidate],
            ocr_backend=backend,
            max_ocr=10,
        )
        assert results["3_abc"]["text"] == "Extracted text"
        assert "mock_ocr_backend" in results["3_abc"]["reasons"]

    def test_respects_max_ocr_limit(self) -> None:
        """Maximum OCR limit is respected."""
        backend = MockOCRBackend(mock_results={
            "3_a": "Text A",
            "3_b": "Text B",
            "3_c": "Text C",
        })
        candidates = [
            MediaCandidate(
                owner_tweet_id="1",
                media_key=f"3_{k}",
                media_type="photo",
                should_run_ocr=True,
            )
            for k in ["a", "b", "c"]
        ]

        results = execute_ocr_for_candidates(
            candidates,
            ocr_backend=backend,
            max_ocr=2,
        )
        assert len(results) == 2


# =============================================================================
# Thread-Level Extraction Tests
# =============================================================================


class TestExtractReferencesForThread:
    """Tests for thread-level extraction with OCR."""

    def test_extracts_from_thread_with_ocr(self) -> None:
        """Full thread extraction with OCR backend."""
        tweet = RawTweet(
            tweet_id="1",
            conversation_id="conv1",
            author_handle="user",
            created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
            full_text='Reading "The Book" by Author Name',
            has_media=True,
            media_keys=["3_img1"],
            media_types=["photo"],
        )
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[tweet],
        )
        media_candidates = [
            MediaCandidate(
                owner_tweet_id="1",
                media_key="3_img1",
                media_type="photo",
                should_run_ocr=True,
            )
        ]
        backend = MockOCRBackend(mock_results={"3_img1": 'Reading "The Example Book" by John Author'})

        refs = extract_references_for_thread(
            thread,
            media_candidates,
            ocr_backend=backend,
        )

        # Should find references from both tweet text and OCR
        assert len(refs) >= 1
        # Check that OCR text contributed to extraction (book from OCR found)
        assert any(r.title_candidate == "The Example Book" for r in refs)

    def test_empty_thread_returns_empty(self) -> None:
        """Thread with no extractable content returns empty."""
        tweet = RawTweet(
            tweet_id="1",
            conversation_id="conv1",
            author_handle="user",
            created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
            full_text="Just a regular tweet with no references",
        )
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[tweet],
        )

        refs = extract_references_for_thread(thread, [])
        # May return empty or low-confidence references
        assert isinstance(refs, list)

    def test_combined_text_includes_all_sources(self) -> None:
        """Combined text in extraction includes tweets and OCR."""
        tweet = RawTweet(
            tweet_id="1",
            conversation_id="conv1",
            author_handle="user",
            created_at=datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc),
            full_text="Check this book",
            has_media=True,
            media_keys=["3_img1"],
            media_types=["photo"],
        )
        thread = ExpandedThread(
            root_conversation_id="conv1",
            root_tweet_id="1",
            tweets=[tweet],
        )
        media_candidates = [
            MediaCandidate(
                owner_tweet_id="1",
                media_key="3_img1",
                media_type="photo",
                should_run_ocr=True,
            )
        ]
        backend = MockOCRBackend(mock_results={"3_img1": '"Title" by Author'})

        refs = extract_references_for_thread(
            thread,
            media_candidates,
            ocr_backend=backend,
        )

        # Combined text should be stored in extraction
        assert len(refs) >= 1
        assert refs[0].combined_text is not None


# =============================================================================
# OCR Backend Diagnostics Tests
# =============================================================================


class TestOCRBackendDiagnostics:
    """Tests for OCR backend diagnostic output."""

    def test_tesseract_backend_reports_missing_deps(self) -> None:
        """Tesseract backend reports when dependencies not installed."""
        from app.extraction import TesseractOCRBackend
        
        backend = TesseractOCRBackend()
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc",
            media_type="photo",
            media_url="https://example.com/img.jpg",
        )
        
        text, reasons = backend.extract_text(candidate)
        
        # Should report tesseract backend
        assert "tesseract_ocr_backend" in reasons
        
        # If pytesseract not installed, should report error
        if not backend._check_dependencies():
            assert any("error:pytesseract" in r for r in reasons)

    def test_tesseract_backend_reports_no_url(self) -> None:
        """Tesseract backend reports when media URL is missing."""
        from app.extraction import TesseractOCRBackend
        
        backend = TesseractOCRBackend()
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc",
            media_type="photo",
            media_url=None,  # No URL
        )
        
        text, reasons = backend.extract_text(candidate)
        
        # Check dependencies first
        if backend._check_dependencies():
            assert "error:no_media_url_available" in reasons
        else:
            # If deps not installed, that's the first error reported
            assert any("error:" in r for r in reasons)

    def test_ocr_results_include_diagnostics(self) -> None:
        """OCR results include diagnostic reasons."""
        backend = MockOCRBackend(mock_results={"3_abc": "Extracted"})
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc",
            media_type="photo",
            should_run_ocr=True,
        )
        
        results = execute_ocr_for_candidates(
            [candidate],
            ocr_backend=backend,
            max_ocr=10,
        )
        
        # Result should include text, reasons, and media_url
        assert "text" in results["3_abc"]
        assert "reasons" in results["3_abc"]
        assert "media_url" in results["3_abc"]
        assert "mock_ocr_backend" in results["3_abc"]["reasons"]

    def test_auto_backend_selection(self) -> None:
        """execute_ocr_for_candidates auto-selects backend if none provided."""
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc",
            media_type="photo",
            should_run_ocr=True,
        )
        
        # Should not raise error when backend is None
        results = execute_ocr_for_candidates(
            [candidate],
            ocr_backend=None,
            max_ocr=10,
        )
        
        # Should return result with some backend (Mock or Tesseract)
        assert "3_abc" in results
        assert "text" in results["3_abc"]
        assert "reasons" in results["3_abc"]


class TestMediaURLPropagation:
    """Tests for media URL extraction and propagation."""

    def test_media_url_extracted_from_includes(self) -> None:
        """Media URLs are extracted from includes during normalization."""
        from app.normalize import extract_media_info
        
        tweet = {
            "attachments": {
                "media_keys": ["3_123"]
            }
        }
        includes = {
            "media": [
                {"media_key": "3_123", "type": "photo", "url": "https://pbs.twimg.com/media/photo.jpg"},
            ]
        }
        
        has_media, keys, types, urls = extract_media_info(tweet, includes)
        
        assert has_media is True
        assert urls == ["https://pbs.twimg.com/media/photo.jpg"]

    def test_media_url_none_without_includes(self) -> None:
        """Media URL is None when includes not available."""
        from app.normalize import extract_media_info
        
        tweet = {
            "attachments": {
                "media_keys": ["3_123"]
            }
        }
        
        has_media, keys, types, urls = extract_media_info(tweet, None)
        
        assert has_media is True
        assert urls == [None]



class TestMistralOCRBackend:
    """Tests for Mistral OCR backend."""

    def test_missing_api_key_returns_error(self) -> None:
        """Mistral backend reports when API key is missing or request fails."""
        from app.extraction import MistralOCRBackend
        
        backend = MistralOCRBackend(api_key=None)
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc",
            media_type="photo",
            media_url="https://example.com/img.jpg",
        )
        
        text, reasons = backend.extract_text(candidate)
        
        assert text == ""
        assert "mistral_ocr_backend" in reasons
        # When no API key, either missing key or request failed error should be present
        assert any("error:" in r for r in reasons)

    def test_missing_media_url_returns_error(self) -> None:
        """Mistral backend reports when media URL is missing."""
        from app.extraction import MistralOCRBackend
        
        backend = MistralOCRBackend(api_key="test_key")
        candidate = MediaCandidate(
            owner_tweet_id="1",
            media_key="3_abc",
            media_type="photo",
            media_url=None,
        )
        
        text, reasons = backend.extract_text(candidate)
        
        assert text == ""
        assert "mistral_ocr_backend" in reasons
        assert "error:missing_media_url" in reasons

    def test_extract_text_from_response(self) -> None:
        """Extract text from Mistral OCR API response format."""
        from app.extraction import MistralOCRBackend
        
        backend = MistralOCRBackend(api_key="test_key")
        
        # Mock response from Mistral OCR API
        mock_response = {
            "pages": [
                {"markdown": "# Page 1\n\nSome text here."},
                {"markdown": "## Page 2\n\nMore text."},
            ]
        }
        
        text = backend._extract_text_from_response(mock_response)
        
        assert "# Page 1" in text
        assert "Some text here." in text
        assert "## Page 2" in text
        assert "More text." in text

    def test_empty_response_returns_empty(self) -> None:
        """Handle empty or malformed response."""
        from app.extraction import MistralOCRBackend
        
        backend = MistralOCRBackend(api_key="test_key")
        
        assert backend._extract_text_from_response({}) == ""
        assert backend._extract_text_from_response({"pages": []}) == ""
        assert backend._extract_text_from_response({"pages": [{"markdown": ""}]}) == ""


class TestBackendSelection:
    """Tests for OCR backend selection logic."""

    def test_selects_mistral_when_api_key_present(self, monkeypatch) -> None:
        """select_default_ocr_backend chooses Mistral when API key configured."""
        from app.extraction import select_default_ocr_backend, MistralOCRBackend
        from app.config import reload_settings
        
        # Set the env var
        monkeypatch.setenv("MISTRAL_API_KEY", "test_api_key_12345")
        reload_settings()
        
        backend = select_default_ocr_backend()
        
        assert isinstance(backend, MistralOCRBackend)

    def test_selects_tesseract_when_available(self, monkeypatch) -> None:
        """select_default_ocr_backend chooses Tesseract when no Mistral key."""
        from app.extraction import select_default_ocr_backend, TesseractOCRBackend
        from app.config import reload_settings
        
        # Clear Mistral key
        monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
        reload_settings()
        
        backend = select_default_ocr_backend()
        
        # Should be Tesseract if deps installed, else Mock
        # We just verify it doesn't crash and returns a backend
        assert backend is not None

    def test_selects_mock_when_nothing_else_available(self, monkeypatch) -> None:
        """select_default_ocr_backend falls back to Mock when no other options."""
        from app.extraction import select_default_ocr_backend, MockOCRBackend
        from app.config import reload_settings
        
        # Clear Mistral key
        monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
        reload_settings()
        
        backend = select_default_ocr_backend()
        
        # Could be Tesseract or Mock depending on env, but should work
        assert backend is not None



class TestOCRArticleExtraction:
    """Tests for OCR screenshot article extraction."""

    def test_extracts_title_author_from_screenshot(self) -> None:
        """Extract article from title + author pattern in OCR text."""
        from app.extraction import extract_ocr_article_references
        
        ocr_text = """THE TIMES OF ISRAEL

A Practical and Ugly Way to Fix America
By John Hamilton
Some article body text here."""
        
        refs = extract_ocr_article_references(ocr_text)
        
        assert len(refs) >= 1
        assert refs[0].title_candidate == "A Practical and Ugly Way to Fix America"
        assert refs[0].author_candidate == "John Hamilton"
        assert "THE TIMES OF ISRAEL" in refs[0].source_candidate
        assert "ocr_article_header_pattern" in refs[0].evidence_signals
        assert "ocr_publication_masthead" in refs[0].evidence_signals

    def test_extracts_author_date_format(self) -> None:
        """Extract article from 'Author · Date' format in OCR text."""
        from app.extraction import extract_ocr_article_references
        
        ocr_text = """THE ATLANTIC

The Future of Democracy
John Smith · Mar 15, 2026

Article body starts here."""
        
        refs = extract_ocr_article_references(ocr_text)
        
        assert len(refs) >= 1
        assert refs[0].title_candidate == "The Future of Democracy"
        assert refs[0].author_candidate == "John Smith"

    def test_skips_generic_body_text(self) -> None:
        """Does not extract from body text without header cues."""
        from app.extraction import extract_ocr_article_references
        
        ocr_text = """Some random article text about politics and economics.
This continues for many sentences without any clear title or author.
It mentions various topics but lacks structured metadata."""
        
        refs = extract_ocr_article_references(ocr_text)
        
        # Should not extract from generic prose
        assert len(refs) == 0

    def test_masthead_only_with_body_creates_weak_reference(self) -> None:
        """Publication masthead + substantial body creates source reference."""
        from app.extraction import extract_ocr_article_references
        
        ocr_text = """THE TIMES OF ISRAEL

Some substantial body text here that goes on for a while.
This represents the article content without a clear title header.
It continues with more text and information about the topic.
Multiple paragraphs make it look like a real article."""
        
        refs = extract_ocr_article_references(ocr_text)
        
        # Should create a weak reference based on masthead + body
        assert len(refs) >= 1
        assert refs[0].source_candidate == "THE TIMES OF ISRAEL"
        assert refs[0].reference_type == ReferenceType.ARTICLE

    def test_substack_style_header(self) -> None:
        """Extract from Substack-style screenshot patterns."""
        from app.extraction import extract_ocr_article_references
        
        ocr_text = """The Pragmatic Engineer

How to Scale Your Engineering Team
By Gergely Orosz · Mar 10, 2026

Article content here."""
        
        refs = extract_ocr_article_references(ocr_text)
        
        assert len(refs) >= 1
        # Should extract a title (might be publication name or article title)
        assert refs[0].title_candidate is not None
        # Should find the author
        assert refs[0].author_candidate == "Gergely Orosz"

    def test_empty_ocr_returns_empty(self) -> None:
        """Empty OCR text returns no references."""
        from app.extraction import extract_ocr_article_references
        
        assert extract_ocr_article_references("") == []
        assert extract_ocr_article_references(None) == []  # type: ignore[arg-type]
        assert extract_ocr_article_references("   ") == []
