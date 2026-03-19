"""Media gating for OCR candidacy.

This module provides conservative scoring for whether an image is worth
OCR processing. It works with available metadata and is designed to be
extensible for future image feature analysis.

No actual OCR is performed here - only gating decisions.

Prompt 4.3 Changes:
- Added rescue path for photos in borderline reference-rich threads
- Strengthened document/reference context signals
- Added analytical context cues for history/academic content
- Improved decision reasons for better inspectability
- Kept OCR bounded and conservative
"""

from __future__ import annotations

from typing import Any

from app.models import CandidateDecision, ExpandedThread, MediaCandidate, RawTweet


# =============================================================================
# Document/Reference Cue Words - Organized by Strength
# =============================================================================

# Strong document cues (weight 1.0) - highest confidence signals
STRONG_DOCUMENT_CUES = [
    "book",
    "chapter",
    "volume",
    "vol",
    "page",
    "pages",
    "paper",
    "bibliography",
    "citation",
    "manuscript",
    "archive",
    "legal",
    "document",
    "report",
    "thesis",
    "dissertation",
    "preprint",
    "study",
    "translation",
    "translate",
]

# Medium document cues (weight 0.7) - good supporting signals
MEDIUM_DOCUMENT_CUES = [
    "excerpt",
    "scan",
    "screenshot",
    "footnote",
    "reference",
    "text",
    "history",
    "historical",
    "article",
    "review",
    "notes",
    "reading",
    "read",
]

# Context cues (weight 0.5) - helpful context signals
CONTEXT_DOCUMENT_CUES = [
    "research",
    "analysis",
    "author",
    "source",
    "discuss",
    "discussion",
    "summary",
    "essay",
]

# Reference/thread context (weight 0.5) - thread structure signals
REFERENCE_CONTEXT_CUES = [
    "thread",
    "book thread",
    "recommend",
    "link",
]

# Analytical context cues (weight 0.6) - Peter_Nimitz style content
# These indicate academic/analytical discussion even without explicit document words
ANALYTICAL_CONTEXT_CUES = [
    "system",
    "expansion",
    "migration",
    "ancient",
    "bronze",
    "iron",
    "age",
    "civilization",
    "culture",
    "empire",
    "dynasty",
    "kingdom",
    "archaeology",
    "archaeological",
    "genetic",
    "dna",
    "population",
    "sample",
    "sequence",
    "study",
    "academic",
    "scholar",
    "historian",
]


# =============================================================================
# Cue Counting Functions
# =============================================================================

def count_document_cues(text: str) -> dict[str, Any]:
    """Count document-related cue words by strength and return which were found.

    Args:
        text: Text to analyze

    Returns:
        Dict with counts and found cues by tier
    """
    text_lower = text.lower()
    result = {
        "strong_count": 0,
        "strong_found": [],
        "medium_count": 0,
        "medium_found": [],
        "context_count": 0,
        "context_found": [],
        "reference_count": 0,
        "reference_found": [],
        "analytical_count": 0,
        "analytical_found": [],
        "total_weighted": 0.0,
    }

    # Strong cues (weight 1.0)
    for cue in STRONG_DOCUMENT_CUES:
        if cue in text_lower:
            count = text_lower.count(cue)
            result["strong_count"] += count
            result["strong_found"].append(cue)
            result["total_weighted"] += count * 1.0

    # Medium cues (weight 0.7)
    for cue in MEDIUM_DOCUMENT_CUES:
        if cue in text_lower:
            count = text_lower.count(cue)
            result["medium_count"] += count
            result["medium_found"].append(cue)
            result["total_weighted"] += count * 0.7

    # Context cues (weight 0.5)
    for cue in CONTEXT_DOCUMENT_CUES:
        if cue in text_lower:
            count = text_lower.count(cue)
            result["context_count"] += count
            result["context_found"].append(cue)
            result["total_weighted"] += count * 0.5

    # Reference/thread context (weight 0.5)
    for cue in REFERENCE_CONTEXT_CUES:
        if cue in text_lower:
            count = text_lower.count(cue)
            result["reference_count"] += count
            result["reference_found"].append(cue)
            result["total_weighted"] += count * 0.5

    # Analytical context cues (weight 0.6)
    for cue in ANALYTICAL_CONTEXT_CUES:
        if cue in text_lower:
            count = text_lower.count(cue)
            result["analytical_count"] += count
            result["analytical_found"].append(cue)
            result["total_weighted"] += count * 0.6

    return result


def has_document_cues(text: str) -> bool:
    """Check if text contains document-related cue words.

    Args:
        text: Text to analyze

    Returns:
        True if document cues found
    """
    result = count_document_cues(text)
    return result["total_weighted"] > 0


def has_strong_reference_context(text: str) -> bool:
    """Check if text has strong reference/document context.

    Args:
        text: Text to analyze

    Returns:
        True if strong reference context detected
    """
    result = count_document_cues(text)
    # Strong reference context = at least one strong cue OR multiple medium cues
    has_strong = result["strong_count"] >= 1
    has_multiple_medium = result["medium_count"] >= 2
    has_strong_analytical = result["analytical_count"] >= 2 and result["total_weighted"] >= 1.0
    return has_strong or has_multiple_medium or has_strong_analytical


def has_medium_reference_context(text: str) -> bool:
    """Check if text has medium reference/document context.

    Args:
        text: Text to analyze

    Returns:
        True if medium reference context detected
    """
    result = count_document_cues(text)
    # Medium context = any strong, or any medium, or multiple context cues
    has_any_strong = result["strong_count"] >= 1
    has_any_medium = result["medium_count"] >= 1
    has_context_combo = result["context_count"] >= 2
    has_analytical = result["analytical_count"] >= 1 and result["total_weighted"] >= 0.5
    return has_any_strong or has_any_medium or has_context_combo or has_analytical


# =============================================================================
# Aspect Ratio Scoring
# =============================================================================

def score_aspect_ratio(width: int | None, height: int | None) -> float:
    """Score aspect ratio for document-likeness.

    Document-like images tend to be portrait or close to 4:3.
    Very wide or very tall images are less likely to be documents.

    Args:
        width: Image width in pixels
        height: Image height in pixels

    Returns:
        Score between 0.0 and 1.0
    """
    if width is None or height is None or height == 0:
        return 0.5  # Neutral when unknown

    ratio = width / height

    # Portrait documents (taller than wide)
    if ratio < 0.8:
        return 0.7
    # Close to square or 4:3
    elif 0.8 <= ratio <= 1.5:
        return 0.6
    # Wide images (landscape)
    elif 1.5 < ratio <= 2.0:
        return 0.4
    # Very wide (panoramas, etc.)
    else:
        return 0.2


# =============================================================================
# Media Candidate Creation
# =============================================================================

def extract_media_url_from_raw_source(
    media_key: str,
    raw_source: dict[str, Any] | None,
) -> str | None:
    """Extract media URL from the raw tweet source.

    X API returns media URLs in the includes.media array.
    We need to match the media_key to find the corresponding URL.

    Args:
        media_key: The media key to look up
        raw_source: The raw tweet source (tweet object from API)

    Returns:
        Media URL if found, None otherwise
    """
    if not raw_source:
        return None

    # The raw_source is the tweet object, but includes are stored
    # in the parent response. For now, we can't access includes directly
    # from the tweet's raw_source. This is a limitation of the current
    # data model - includes would need to be passed separately or
    # stored in the RawTweet.
    return None


def create_media_candidate(
    tweet: RawTweet,
    media_key: str,
    media_type: str,
    thread_candidate_decision: CandidateDecision | None,
    width: int | None = None,
    height: int | None = None,
    media_url: str | None = None,
) -> MediaCandidate:
    """Create a MediaCandidate for a media item.

    Args:
        tweet: The tweet containing this media
        media_key: X media identifier
        media_type: Type of media (photo, video, etc.)
        thread_candidate_decision: Decision for the parent thread
        width: Optional image width
        height: Optional image height
        media_url: Direct URL to media if available

    Returns:
        MediaCandidate with initial scoring
    """
    # Initial conservative scores (will be refined by gating)
    text_density_score: float | None = None
    line_regularity_score: float | None = None
    document_likelihood_score: float | None = None

    return MediaCandidate(
        owner_tweet_id=tweet.tweet_id,
        media_key=media_key,
        media_type=media_type,
        media_url=media_url,
        width=width,
        height=height,
        text_density_score=text_density_score,
        line_regularity_score=text_density_score,
        document_likelihood_score=document_likelihood_score,
        should_run_ocr=False,  # Will be set by gating
        decision_reasons=[],  # Will be populated by gating
    )


# =============================================================================
# Photo Rescue Logic for Borderline Threads
# =============================================================================

def should_rescue_photo(
    candidate: MediaCandidate,
    doc_cues: dict[str, Any],
    has_strong_context: bool,
    has_medium_context: bool,
    thread_is_candidate: bool,
    thread_score: float,
    thread_tweet_count: int,
    is_long_thread: bool,
    is_multi_tweet: bool,
) -> tuple[bool, str | None]:
    """Determine if a photo should be "rescued" for OCR despite not being in a candidate thread.

    This is the key function for Prompt 4.3 - allowing controlled OCR approval
    for promising photos in borderline reference-rich contexts.

    Args:
        candidate: MediaCandidate to evaluate
        doc_cues: Document cue analysis results
        has_strong_context: Whether text has strong reference context
        has_medium_context: Whether text has medium reference context
        thread_is_candidate: Whether parent thread is a processing candidate
        thread_score: The thread's candidate score
        thread_tweet_count: Number of tweets in the thread
        is_long_thread: Whether thread has 3+ tweets
        is_multi_tweet: Whether thread has 2+ tweets

    Returns:
        Tuple of (should_rescue, rescue_reason)
    """
    # Only rescue photos
    if candidate.media_type != "photo":
        return False, None

    # Don't rescue if already a candidate thread (handled separately)
    if thread_is_candidate:
        return False, None

    # Calculate cue thresholds
    strong_cue_count = doc_cues["strong_count"]
    medium_cue_count = doc_cues["medium_count"]
    analytical_cue_count = doc_cues["analytical_count"]
    total_weighted = doc_cues["total_weighted"]

    # Rescue Path 1: Strong reference context + near-threshold thread
    # Thread score 1.0+ with strong document cues suggests borderline candidate
    if thread_score >= 1.0 and has_strong_context:
        return True, "photo_rescued_by_strong_reference_context"

    # Rescue Path 2: Strong reference context + moderately promising thread
    # Thread score 0.5-1.0 with strong cues can be rescued
    if thread_score >= 0.5 and has_strong_context and strong_cue_count >= 1:
        return True, "photo_rescued_by_strong_reference_context"

    # Rescue Path 3: Long substantive thread + document cues
    # 3+ tweets with any document cues suggests analytical content
    if is_long_thread and has_medium_context and total_weighted >= 0.7:
        return True, "photo_rescued_by_multi_tweet_document_thread"

    # Rescue Path 4: Multi-tweet + strong document cues
    # 2+ tweets with strong cues
    if is_multi_tweet and strong_cue_count >= 2:
        return True, "photo_rescued_by_multi_tweet_document_thread"

    # Rescue Path 5: Book/chapter/legal context + any thread length
    # Very strong document signals can rescue even single-tweet threads
    book_chapter_legal = (
        "book" in doc_cues["strong_found"] or
        "chapter" in doc_cues["strong_found"] or
        "legal" in doc_cues["strong_found"] or
        "document" in doc_cues["strong_found"]
    )
    if book_chapter_legal and strong_cue_count >= 2:
        return True, "photo_rescued_by_book_or_chapter_context"

    # Rescue Path 6: History/volume/pages context
    # Historical document signals
    history_volume = (
        "history" in doc_cues["medium_found"] or
        "historical" in doc_cues["medium_found"]
    )
    pages_volume = (
        "page" in doc_cues["strong_found"] or
        "pages" in doc_cues["strong_found"] or
        "volume" in doc_cues["strong_found"] or
        "vol" in doc_cues["strong_found"]
    )
    if (history_volume or pages_volume) and strong_cue_count >= 1:
        return True, "photo_rescued_by_history_or_volume_context"

    # Rescue Path 7: Analytical context for academic/history content
    # Peter_Nimitz style content with analytical cues
    # Relaxed: 2+ analytical cues with thread_score >= 0.75 (was total_weighted >= 1.5)
    if analytical_cue_count >= 2 and thread_score >= 0.75:
        return True, "photo_rescued_by_analytical_context"

    # Rescue Path 8: Multiple medium cues in borderline thread
    # 2+ medium cues in thread score >= 0.75
    if thread_score >= 0.75 and medium_cue_count >= 2:
        return True, "photo_rescued_by_medium_reference_context"

    # Rescue Path 9: Combined analytical + medium cues in borderline thread
    # For content with mixed signal types (e.g., 1 medium + 1 analytical)
    combined_doc_cues = medium_cue_count + analytical_cue_count
    if thread_score >= 0.75 and combined_doc_cues >= 2 and analytical_cue_count >= 1:
        return True, "photo_rescued_by_combined_document_context"

    # No rescue path matched
    return False, None


# =============================================================================
# Media Gating Function
# =============================================================================

def gate_media_candidate(
    candidate: MediaCandidate,
    tweet_text: str,
    thread_is_candidate: bool,
    thread_score: float = 0.0,
    thread_tweet_count: int = 1,
) -> MediaCandidate:
    """Apply gating logic to determine if media should get OCR.

    Prompt 4.3: Relaxed but bounded gate allowing promising photos through.

    Args:
        candidate: MediaCandidate to evaluate
        tweet_text: Text of the owning tweet (or combined thread text)
        thread_is_candidate: Whether parent thread is a processing candidate
        thread_score: The thread's candidate score
        thread_tweet_count: Number of tweets in the thread

    Returns:
        Updated MediaCandidate with should_run_ocr and decision_reasons
    """
    reasons: list[str] = []
    should_run_ocr = False

    # Always note media type
    reasons.append(f"media_type:{candidate.media_type}")

    # Non-photo media are rejected immediately
    if candidate.media_type != "photo":
        reasons.append("non_photo_media")
        candidate.should_run_ocr = False
        candidate.decision_reasons = reasons
        return candidate

    reasons.append("photo_media")

    # Analyze document cues in the text
    doc_cues = count_document_cues(tweet_text)

    # Determine context levels
    has_strong_context = has_strong_reference_context(tweet_text)
    has_medium_context = has_medium_reference_context(tweet_text)

    # Thread characteristics
    is_long_thread = thread_tweet_count >= 3
    is_multi_tweet = thread_tweet_count >= 2

    # Base dimension score (document-likeness from aspect ratio)
    dimension_score = score_aspect_ratio(candidate.width, candidate.height)

    # Record cue findings in reasons
    if doc_cues["strong_found"]:
        reasons.append(f"tweet_has_strong_reference_cues:{','.join(doc_cues['strong_found'][:4])}")
    if doc_cues["medium_found"]:
        reasons.append(f"tweet_has_medium_reference_cues:{','.join(doc_cues['medium_found'][:3])}")
    if doc_cues["analytical_found"]:
        reasons.append(f"tweet_has_analytical_cues:{','.join(doc_cues['analytical_found'][:3])}")

    # Record thread context
    reasons.append(f"thread_score:{thread_score:.2f}")
    reasons.append(f"thread_tweet_count:{thread_tweet_count}")

    if thread_is_candidate:
        reasons.append("thread_is_candidate")

    # OCR APPROVAL PATHS (in order of priority)

    # Path 1: Thread is candidate - approve photos with any reference context
    if thread_is_candidate:
        # Any photo in a candidate thread gets OCR (bounded by candidate selection)
        should_run_ocr = True
        if has_strong_context:
            reasons.append("photo_with_strong_reference_context")
        elif has_medium_context:
            reasons.append("photo_with_medium_reference_context")
        else:
            reasons.append("photo_in_candidate_thread")

    # Path 2: Try to rescue photos in borderline threads
    elif not should_run_ocr:
        should_rescue, rescue_reason = should_rescue_photo(
            candidate=candidate,
            doc_cues=doc_cues,
            has_strong_context=has_strong_context,
            has_medium_context=has_medium_context,
            thread_is_candidate=thread_is_candidate,
            thread_score=thread_score,
            thread_tweet_count=thread_tweet_count,
            is_long_thread=is_long_thread,
            is_multi_tweet=is_multi_tweet,
        )

        if should_rescue and rescue_reason:
            should_run_ocr = True
            reasons.append(rescue_reason)

    # Path 3: Strong standalone document signals (overrides non-candidate status)
    # This catches obvious document photos even in weak threads
    if not should_run_ocr and candidate.media_type == "photo":
        if doc_cues["strong_count"] >= 3:
            should_run_ocr = True
            reasons.append("photo_with_strong_standalone_document_signals")
        elif doc_cues["strong_count"] >= 2 and doc_cues["total_weighted"] >= 2.0:
            should_run_ocr = True
            reasons.append("photo_with_multiple_document_cues")
        elif doc_cues["strong_count"] >= 1 and dimension_score >= 0.6:
            # Strong cue + document-like aspect ratio
            should_run_ocr = True
            reasons.append("photo_with_document_cue_and_ratio")

    # REJECTION REASONS

    if not should_run_ocr:
        # Determine why it was rejected
        if not has_medium_context:
            reasons.append("no_reference_or_document_context")
        elif thread_score < 0.5:
            reasons.append("thread_score_too_low_for_photo_context")
        else:
            reasons.append("thread_not_candidate_and_no_rescue_signals")

    # SCORE ESTIMATION

    if should_run_ocr:
        # Base score for approved photos
        base_score = 0.5

        # Boost based on cue strength
        if doc_cues["strong_count"] >= 2:
            base_score += 0.15
        elif doc_cues["strong_count"] >= 1:
            base_score += 0.1

        if doc_cues["medium_count"] >= 2:
            base_score += 0.1

        if doc_cues["analytical_count"] >= 2:
            base_score += 0.05

        # Dimension bonus
        if dimension_score >= 0.6:
            base_score += 0.05

        candidate.text_density_score = min(base_score + (0.03 * doc_cues["total_weighted"]), 0.8)
        candidate.line_regularity_score = min(0.5 + (0.05 * doc_cues["strong_count"]), 0.7)
        candidate.document_likelihood_score = min(0.55 + (0.05 * doc_cues["total_weighted"]), 0.85)
    else:
        # Conservative scores for rejected photos
        candidate.text_density_score = 0.3
        candidate.line_regularity_score = 0.3
        candidate.document_likelihood_score = 0.25

    candidate.should_run_ocr = should_run_ocr
    candidate.decision_reasons = reasons

    return candidate


# =============================================================================
# Thread-Level Media Extraction
# =============================================================================

def extract_media_from_thread(
    thread: ExpandedThread,
    thread_candidate_decision: CandidateDecision | None,
    seen_media_keys: set[str] | None = None,
) -> list[MediaCandidate]:
    """Extract all media items from a thread as MediaCandidates.

    Args:
        thread: ExpandedThread to scan
        thread_candidate_decision: Decision for this thread
        seen_media_keys: Set of already-seen media keys for deduplication

    Returns:
        List of MediaCandidate objects
    """
    if seen_media_keys is None:
        seen_media_keys = set()

    candidates: list[MediaCandidate] = []
    thread_is_candidate = (
        thread_candidate_decision.is_candidate if thread_candidate_decision else False
    )
    thread_score = thread_candidate_decision.score if thread_candidate_decision else 0.0
    thread_tweet_count = len(thread.tweets)

    # Get combined thread text for context
    combined_text = thread.combined_text()

    for tweet in thread.tweets:
        if not tweet.has_media or not tweet.media_keys:
            continue

        for i, media_key in enumerate(tweet.media_keys):
            # Deduplicate
            if media_key in seen_media_keys:
                continue
            seen_media_keys.add(media_key)

            # Get media type and URL
            media_type = (
                tweet.media_types[i]
                if i < len(tweet.media_types)
                else "unknown"
            )
            media_url = (
                tweet.media_urls[i]
                if i < len(tweet.media_urls)
                else None
            )

            # Create candidate (no dimensions yet - would need raw API includes)
            candidate = create_media_candidate(
                tweet=tweet,
                media_key=media_key,
                media_type=media_type,
                thread_candidate_decision=thread_candidate_decision,
                width=None,  # Not available in normalized data
                height=None,
                media_url=media_url,
            )

            # Use tweet text OR combined thread text for better context
            # Prefer tweet text if it has document cues, otherwise use combined
            tweet_doc_cues = count_document_cues(tweet.full_text)
            if tweet_doc_cues["total_weighted"] > 0:
                context_text = tweet.full_text
            else:
                context_text = combined_text

            # Apply gating with thread context
            gated = gate_media_candidate(
                candidate=candidate,
                tweet_text=context_text,
                thread_is_candidate=thread_is_candidate,
                thread_score=thread_score,
                thread_tweet_count=thread_tweet_count,
            )

            candidates.append(gated)

    return candidates


# =============================================================================
# Batch Media Collection
# =============================================================================

def collect_media_candidates(
    thread_decisions: list[tuple[ExpandedThread, CandidateDecision]],
    max_candidates: int | None = None,
) -> list[MediaCandidate]:
    """Collect and gate media candidates from all threads.

    Args:
        thread_decisions: List of (thread, decision) tuples
        max_candidates: Optional cap on total candidates

    Returns:
        List of gated MediaCandidate objects
    """
    all_candidates: list[MediaCandidate] = []
    seen_media_keys: set[str] = set()

    for thread, decision in thread_decisions:
        candidates = extract_media_from_thread(
            thread=thread,
            thread_candidate_decision=decision,
            seen_media_keys=seen_media_keys,
        )
        all_candidates.extend(candidates)

    # Apply cap if specified
    if max_candidates is not None and len(all_candidates) > max_candidates:
        # Prioritize candidates approved for OCR, then by thread score
        def sort_key(c: MediaCandidate) -> tuple:
            # False (should run) comes first, then higher document likelihood
            doc_score = c.document_likelihood_score or 0
            return (not c.should_run_ocr, -doc_score)

        all_candidates.sort(key=sort_key)
        all_candidates = all_candidates[:max_candidates]

    return all_candidates


# =============================================================================
# Utility Functions
# =============================================================================

def count_ocr_candidates(candidates: list[MediaCandidate]) -> int:
    """Count how many media candidates are flagged for OCR.

    Args:
        candidates: List of MediaCandidate objects

    Returns:
        Count of candidates with should_run_ocr=True
    """
    return sum(1 for c in candidates if c.should_run_ocr)


def get_ocr_approval_stats(candidates: list[MediaCandidate]) -> dict[str, Any]:
    """Get statistics about OCR approval decisions.

    Args:
        candidates: List of MediaCandidate objects

    Returns:
        Dict with approval statistics
    """
    total = len(candidates)
    approved = sum(1 for c in candidates if c.should_run_ocr)
    rejected = total - approved

    # Count by rescue reason
    rescue_reasons: dict[str, int] = {}
    rejection_reasons: dict[str, int] = {}

    for c in candidates:
        if c.should_run_ocr:
            for reason in c.decision_reasons:
                if "rescued" in reason or "reference_context" in reason:
                    rescue_reasons[reason] = rescue_reasons.get(reason, 0) + 1
                    break
        else:
            for reason in c.decision_reasons:
                if "rejected" in reason or "no_" in reason or "_too_low" in reason:
                    rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
                    break

    return {
        "total_candidates": total,
        "approved_for_ocr": approved,
        "rejected": rejected,
        "approval_rate": approved / total if total > 0 else 0.0,
        "rescue_reasons": rescue_reasons,
        "rejection_reasons": rejection_reasons,
    }
