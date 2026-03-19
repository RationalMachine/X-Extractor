"""Candidate filtering for tweets and threads.

This module provides deterministic, inspectable scoring for whether
a thread is worth further processing. It uses weighted heuristics
based on transparent signals like URLs, media, cue words, and content type.

No hidden ML. No magic. Just explicit scoring.
"""

from __future__ import annotations

import re
from typing import Any

from app.config import Settings
from app.models import CandidateDecision, ExpandedThread, RawTweet


# =============================================================================
# URL Classification with Domain Tiers
# =============================================================================

URL_CATEGORY_ACADEMIC = "academic"
URL_CATEGORY_PUBLISHER = "publisher"
URL_CATEGORY_GENERIC_EXTERNAL = "generic_external"
URL_CATEGORY_X_MEDIA = "x_media"
URL_CATEGORY_X_STATUS = "x_status"
URL_CATEGORY_UNKNOWN = "unknown"

# Academic and research domains
ACADEMIC_DOMAINS = [
    "jstor.org",
    "doi.org",
    "arxiv.org",
    "ssrn.com",
    "pubmed",
    "ncbi.nlm.nih.gov",
    "academia.edu",
    "researchgate.net",
    "muse.jhu.edu",
    "cambridge.org/core",  # More specific to avoid matching cambridge.org press
    "oxfordacademic.com",
    "springer.com",
    "springerlink.com",
    "ieee.org",
    "acm.org",
    "nature.com",
    "science.org",
    "pnas.org",
    "tandfonline.com",
    "sciencedirect.com",
    "wiley.com",
    ".edu",  # Keep this last as it's a broad match
]

# Publisher and book domains
PUBLISHER_DOMAINS = [
    "amazon.com",
    "goodreads.com",
    "books.google.com",
    "press.",
    "universitypress",
    "catalog",
    "barnesandnoble.com",
    "bookshop.org",
    "openlibrary.org",
    "gutenberg.org",
    "hachette",
    "harpercollins",
    "penguin",
    "randomhouse",
    "macmillan",
    "simonandschuster",
    "scholastic",
]

# X/Twitter domains to exclude
X_DOMAINS = ["twitter.com", "x.com", "t.co"]


# =============================================================================
# Reference Cue Word Tiers
# =============================================================================

# Strong reference cues - these get higher weight (1.25)
STRONG_REFERENCE_CUES = [
    "book",
    "thread",
    "chapter",
    "volume",
    "vol",
    "paper",
    "preprint",
    "thesis",
    "dissertation",
    "bibliography",
    "translation",
    "translate",
    "legal",
    "document",
    "manuscript",
    "archive",
    "source",
    "citation",
]

# Standard reference cues - normal weight (0.75)
STANDARD_REFERENCE_CUES = [
    "page",
    "pages",
    "pp",
    "article",
    "report",
    "study",
    "research",
    "analysis",
    "review",
    "notes",
    "excerpt",
    "reading",
    "read",
    "history",
    "historical",
]

# Context cues - these help identify reference-rich context (0.5)
CONTEXT_CUES = [
    "author",
    "recommend",
    "link",
    "essay",
    "summary",
]

# Combination patterns that strongly suggest reference content
COMBO_PATTERNS = [
    # (pattern_name, cue1, cue2, bonus)
    ("book_thread", "book", "thread", 0.75),
    ("chapter_translate", "chapter", "translate", 0.75),
    ("chapter_translation", "chapter", "translation", 0.75),
    ("history_vol", "history", "vol", 0.75),
    ("history_volume", "history", "volume", 0.75),
    ("history_pages", "history", "pages", 0.75),
    ("legal_document", "legal", "document", 0.75),
    ("paper_preprint", "paper", "preprint", 0.5),
    ("bibliography_citation", "bibliography", "citation", 0.5),
    ("thesis_dissertation", "thesis", "dissertation", 0.5),
]


def classify_url_detailed(url: str) -> str:
    """Classify a URL into detailed categories for scoring.

    Args:
        url: The URL to classify

    Returns:
        Category string (URL_CATEGORY_* constants)
    """
    url_lower = url.lower()

    # X/Twitter media URLs (not true external references)
    if "/photo/" in url_lower:
        return URL_CATEGORY_X_MEDIA

    # X/Twitter status/quoted tweet URLs
    if "/status/" in url_lower or "/tweet/" in url_lower:
        if "/media" in url_lower:
            return URL_CATEGORY_X_MEDIA
        return URL_CATEGORY_X_STATUS

    # X domain variations
    for domain in X_DOMAINS:
        if domain in url_lower:
            return URL_CATEGORY_X_STATUS

    # Academic domains (strongest signal)
    for domain in ACADEMIC_DOMAINS:
        if domain in url_lower:
            return URL_CATEGORY_ACADEMIC

    # Publisher/book domains (medium signal)
    for domain in PUBLISHER_DOMAINS:
        if domain in url_lower:
            return URL_CATEGORY_PUBLISHER

    # External reference URLs (generic)
    return URL_CATEGORY_GENERIC_EXTERNAL


def classify_url(url: str) -> str:
    """Classify a URL by type for scoring purposes (backward compatible).

    Distinguishes between:
    - External reference URLs (articles, books, papers)
    - X internal media URLs (photos)
    - X status/quoted tweet URLs
    - Unknown/other

    Args:
        url: The URL to classify

    Returns:
        Category string (URL_CATEGORY_* constants)
    """
    detailed = classify_url_detailed(url)
    if detailed in (URL_CATEGORY_ACADEMIC, URL_CATEGORY_PUBLISHER, URL_CATEGORY_GENERIC_EXTERNAL):
        return URL_CATEGORY_GENERIC_EXTERNAL
    return detailed


def count_external_urls(thread: ExpandedThread) -> int:
    """Count unique external URLs in a thread.

    Args:
        thread: ExpandedThread to analyze

    Returns:
        Count of external URLs (excludes X media/status links)
    """
    all_urls = thread.all_urls()
    external_urls = [u for u in all_urls if classify_url(u) == URL_CATEGORY_GENERIC_EXTERNAL]
    return len(set(external_urls))


def count_urls_by_category(thread: ExpandedThread) -> dict[str, int]:
    """Count URLs by category for weighted scoring.

    Args:
        thread: ExpandedThread to analyze

    Returns:
        Dict mapping category to count
    """
    all_urls = thread.all_urls()
    counts: dict[str, int] = {
        URL_CATEGORY_ACADEMIC: 0,
        URL_CATEGORY_PUBLISHER: 0,
        URL_CATEGORY_GENERIC_EXTERNAL: 0,
        URL_CATEGORY_X_STATUS: 0,
        URL_CATEGORY_X_MEDIA: 0,
    }

    for url in all_urls:
        category = classify_url_detailed(url)
        if category in counts:
            counts[category] += 1

    return counts


# =============================================================================
# Enhanced Cue Word Scoring
# =============================================================================

def count_cue_words_tiered(text: str) -> dict[str, Any]:
    """Count cue words by tier with detailed breakdown.

    Args:
        text: Text to search

    Returns:
        Dict with counts and found words by tier
    """
    text_lower = text.lower()
    result = {
        "strong_count": 0,
        "strong_found": [],
        "standard_count": 0,
        "standard_found": [],
        "context_count": 0,
        "context_found": [],
        "total_score": 0.0,
    }

    # Strong cues (weight 1.25)
    for word in STRONG_REFERENCE_CUES:
        pattern = r"\b" + re.escape(word.lower()) + r"\b"
        matches = re.findall(pattern, text_lower)
        if matches:
            result["strong_count"] += len(matches)
            result["strong_found"].append(word)
            result["total_score"] += len(matches) * 1.25

    # Standard cues (weight 0.75)
    for word in STANDARD_REFERENCE_CUES:
        pattern = r"\b" + re.escape(word.lower()) + r"\b"
        matches = re.findall(pattern, text_lower)
        if matches:
            result["standard_count"] += len(matches)
            result["standard_found"].append(word)
            result["total_score"] += len(matches) * 0.75

    # Context cues (weight 0.5)
    for word in CONTEXT_CUES:
        pattern = r"\b" + re.escape(word.lower()) + r"\b"
        matches = re.findall(pattern, text_lower)
        if matches:
            result["context_count"] += len(matches)
            result["context_found"].append(word)
            result["total_score"] += len(matches) * 0.5

    return result


def check_combo_patterns(text: str) -> list[tuple[str, float]]:
    """Check for high-value combination patterns.

    Args:
        text: Text to analyze

    Returns:
        List of (pattern_name, bonus) tuples for matched combos
    """
    text_lower = text.lower()
    matched = []

    for pattern_name, cue1, cue2, bonus in COMBO_PATTERNS:
        # Check if both cues appear (word boundary match)
        pat1 = r"\b" + re.escape(cue1.lower()) + r"\b"
        pat2 = r"\b" + re.escape(cue2.lower()) + r"\b"
        if re.search(pat1, text_lower) and re.search(pat2, text_lower):
            matched.append((pattern_name, bonus))

    return matched


# =============================================================================
# Thread Signal Extraction
# =============================================================================

def has_media(thread: ExpandedThread) -> bool:
    """Check if thread contains any media.

    Args:
        thread: ExpandedThread to analyze

    Returns:
        True if any tweet has media
    """
    return any(t.has_media for t in thread.tweets)


def has_quoted_tweet(thread: ExpandedThread) -> bool:
    """Check if thread contains any quoted tweets.

    Args:
        thread: ExpandedThread to analyze

    Returns:
        True if any tweet quotes another tweet
    """
    return any(t.is_quote_tweet for t in thread.tweets)


def is_substantive_tweet(tweet: RawTweet) -> bool:
    """Check if a tweet has substantive content (not just chatter).

    Args:
        tweet: RawTweet to analyze

    Returns:
        True if tweet appears substantive
    """
    text = tweet.full_text.strip()
    # At least 20 chars and not just RT or minimal reply
    if len(text) < 20:
        return False
    # Not just "RT @..."
    if text.lower().startswith("rt @"):
        return False
    return True


def count_substantive_tweets(thread: ExpandedThread) -> int:
    """Count tweets with substantive content.

    Args:
        thread: ExpandedThread to analyze

    Returns:
        Count of substantive tweets
    """
    return sum(1 for t in thread.tweets if is_substantive_tweet(t))


def extract_thread_signals(
    thread: ExpandedThread,
    cue_words: list[str],
) -> dict[str, Any]:
    """Extract all scoring signals from a thread.

    Args:
        thread: ExpandedThread to analyze
        cue_words: List of cue words from config

    Returns:
        Dictionary of signal names to values
    """
    combined_text = thread.combined_text()
    all_tweets = thread.tweets

    # Tiered cue word analysis
    cue_analysis = count_cue_words_tiered(combined_text)

    signals = {
        "tweet_count": len(all_tweets),
        "substantive_tweet_count": count_substantive_tweets(thread),
        "external_url_count": count_external_urls(thread),
        "url_category_counts": count_urls_by_category(thread),
        "has_media": has_media(thread),
        "has_quoted_tweet": has_quoted_tweet(thread),
        "cue_analysis": cue_analysis,
        "cue_word_count": cue_analysis["strong_count"] + cue_analysis["standard_count"],
        "is_multi_tweet": len(all_tweets) > 1,
        "is_long_thread": len(all_tweets) >= 3,
        "combo_patterns": check_combo_patterns(combined_text),
    }

    # Additional per-tweet signals
    url_counts = signals["url_category_counts"]

    signals["bare_link_tweet_count"] = sum(
        1
        for t in all_tweets
        if len(t.full_text.strip()) < 100
        and t.urls
        and classify_url(t.urls[0]) == URL_CATEGORY_GENERIC_EXTERNAL
    )

    # Smarter retweet detection - check if RT has reference value
    signals["retweet_only_count"] = 0
    signals["reference_rich_retweet_count"] = 0
    for t in all_tweets:
        if t.full_text.strip().lower().startswith("rt @"):
            # Check if retweet has valuable signals
            has_external = bool(t.urls and any(classify_url(u) == URL_CATEGORY_GENERIC_EXTERNAL for u in t.urls))
            # Use tiered cue analysis for RT text
            rt_cues = count_cue_words_tiered(t.full_text)
            has_cues = rt_cues["total_score"] > 0
            if has_external or has_cues:
                signals["reference_rich_retweet_count"] += 1
            else:
                signals["retweet_only_count"] += 1

    # Smarter low-info reply detection
    signals["low_info_reply_count"] = 0
    for t in all_tweets:
        if t.is_reply and len(t.full_text.strip()) < 50:
            # Don't penalize if it has external links or cue words
            has_external = bool(t.urls and any(classify_url(u) == URL_CATEGORY_GENERIC_EXTERNAL for u in t.urls))
            reply_cues = count_cue_words_tiered(t.full_text)
            has_cues = reply_cues["total_score"] > 0
            is_quote = t.is_quote_tweet
            if not has_external and not has_cues and not is_quote:
                signals["low_info_reply_count"] += 1

    return signals


# =============================================================================
# Thread Scoring
# =============================================================================

def score_thread_candidate(
    thread: ExpandedThread,
    cue_words: list[str],
    score_threshold: float = 2.0,
) -> CandidateDecision:
    """Score a thread and produce a CandidateDecision.

    Uses weighted heuristics to determine if a thread is worth
    further processing. All scoring is explicit and inspectable.

    Scoring weights:
    - Academic URLs: +3.0 each (max +9.0)
    - Publisher/book URLs: +2.5 each (max +7.5)
    - Generic external URLs: +2.0 each (max +6.0)
    - Has media: +1.5
    - Has quoted tweet: +1.5
    - Strong reference cues (book, thread, chapter, etc.): +1.25 each
    - Standard cues (page, article, report, etc.): +0.75 each
    - Context cues (author, recommend, etc.): +0.5 each
    - Multi-tweet thread (2 tweets): +1.5
    - Long thread (3+ tweets): +2.0
    - Substantive multi-tweet thread: +0.5
    - Bare external link reply: +1.0
    - Reference-rich retweet: +0.5
    - Retweet only: -0.75
    - Low-info reply: -0.5

    Combination bonuses:
    - book + thread: +0.75
    - chapter + translate: +0.75
    - history + vol/pages: +0.75
    - legal + document: +0.75
    - External URL + cue word: +0.5
    - Media + cue word: +0.5
    - Quoted tweet + external URL: +0.5
    - Multi-tweet + cue words: +0.5

    Borderline save:
    - Score 1.25-1.99 with strong reference cues: saved
    - Score 1.25-1.99 with media + document context: saved

    Args:
        thread: ExpandedThread to score
        cue_words: List of cue words from config
        score_threshold: Minimum score to be considered a candidate

    Returns:
        CandidateDecision with score and reasons
    """
    signals = extract_thread_signals(thread, cue_words)
    reasons: list[str] = []
    score = 0.0

    # URL scoring by category with detailed reasons
    url_counts = signals["url_category_counts"]

    academic_count = url_counts[URL_CATEGORY_ACADEMIC]
    if academic_count > 0:
        academic_score = min(academic_count * 3.0, 9.0)
        score += academic_score
        reasons.append(f"has_external_url:academic:{academic_count}")

    publisher_count = url_counts[URL_CATEGORY_PUBLISHER]
    if publisher_count > 0:
        publisher_score = min(publisher_count * 2.5, 7.5)
        score += publisher_score
        reasons.append(f"has_external_url:publisher:{publisher_count}")

    generic_count = url_counts[URL_CATEGORY_GENERIC_EXTERNAL]
    if generic_count > 0:
        generic_score = min(generic_count * 2.0, 6.0)
        score += generic_score
        reasons.append(f"has_external_url:generic:{generic_count}")

    x_status_count = url_counts[URL_CATEGORY_X_STATUS]
    if x_status_count > 0:
        # Small positive for quoted tweet context, but not as strong as external
        score += min(x_status_count * 0.25, 1.0)
        reasons.append(f"has_x_status_link:{x_status_count}")

    # Media and quoted tweets
    if signals["has_media"]:
        score += 1.5
        reasons.append("has_media")

    if signals["has_quoted_tweet"]:
        score += 1.5
        reasons.append("has_quoted_tweet")

    # Tiered cue word scoring
    cue_analysis = signals["cue_analysis"]

    if cue_analysis["strong_count"] > 0:
        # Cap strong cues to prevent runaway scores
        strong_score = min(cue_analysis["total_score"], 6.0)
        score += strong_score
        reasons.append(f"contains_strong_reference_cues:{','.join(cue_analysis['strong_found'][:4])}")

    if cue_analysis["standard_count"] > 0 and cue_analysis["strong_count"] == 0:
        # Only log standard cues if no strong cues (to keep reasons concise)
        reasons.append(f"contains_cue_words:{','.join(cue_analysis['standard_found'][:3])}")

    if cue_analysis["context_count"] > 0 and cue_analysis["strong_count"] == 0 and cue_analysis["standard_count"] == 0:
        reasons.append(f"contains_context_cues:{','.join(cue_analysis['context_found'][:3])}")

    # Multi-tweet structure bonuses
    if signals["is_long_thread"]:
        # 3+ tweets gets higher bonus
        score += 2.0
        reasons.append(f"multi_tweet_substantive_thread:{signals['tweet_count']}")
    elif signals["is_multi_tweet"]:
        # 2 tweets gets base bonus
        score += 1.5
        reasons.append(f"multi_tweet_thread:{signals['tweet_count']}")

    # Substantive content bonus for multi-tweet threads
    if signals["is_multi_tweet"] and signals["substantive_tweet_count"] >= 2:
        score += 0.5
        reasons.append("substantive_multi_tweet_content")

    # Bare external link replies
    bare_link_count = signals["bare_link_tweet_count"]
    if bare_link_count > 0:
        score += bare_link_count * 1.0
        reasons.append(f"bare_external_link_reply:{bare_link_count}")

    # Reference-rich retweets
    ref_rich_rt_count = signals["reference_rich_retweet_count"]
    if ref_rich_rt_count > 0:
        score += ref_rich_rt_count * 0.5
        reasons.append(f"retweet_only_but_reference_rich:{ref_rich_rt_count}")

    # Combination pattern bonuses
    combo_patterns = signals["combo_patterns"]
    for pattern_name, bonus in combo_patterns:
        score += bonus
        reasons.append(f"combo:{pattern_name}")

    # Standard combination bonuses
    has_external = academic_count > 0 or publisher_count > 0 or generic_count > 0
    has_strong_cues = cue_analysis["strong_count"] > 0
    has_any_cues = cue_analysis["total_score"] > 0

    if has_external and has_any_cues:
        score += 0.5
        reasons.append("combo:external_url+cue_word")

    if signals["has_media"] and has_any_cues:
        score += 0.5
        reasons.append("combo:media+cue_word")

    if signals["has_quoted_tweet"] and has_external:
        score += 0.5
        reasons.append("combo:quoted_tweet+external_url")

    if signals["is_multi_tweet"] and has_any_cues:
        score += 0.5
        reasons.append("combo:multi_tweet+cue_words")

    # Negative signals
    rt_count = signals["retweet_only_count"]
    if rt_count > 0:
        score -= rt_count * 0.75
        reasons.append(f"retweet_only:{rt_count}")

    low_info_count = signals["low_info_reply_count"]
    if low_info_count > 0:
        score -= low_info_count * 0.5
        reasons.append(f"low_information_reply_without_reference_signals:{low_info_count}")

    # Ensure score is non-negative
    score = max(0.0, score)

    # Borderline save mechanism (1.25-1.99 with strong signals)
    borderline_saved = False
    if 1.25 <= score < score_threshold:
        # Check for strong reference signals that warrant saving
        if has_strong_cues:
            borderline_saved = True
            reasons.append("borderline_saved_by_strong_reference_cues")
        elif signals["has_media"] and has_any_cues:
            borderline_saved = True
            reasons.append("borderline_saved_by_media_and_document_context")
        elif signals["is_long_thread"] and has_any_cues:
            borderline_saved = True
            reasons.append("borderline_saved_by_multi_tweet_reference_pattern")
        elif combo_patterns:
            borderline_saved = True
            reasons.append("borderline_saved_by_reference_combo_pattern")

    # Determine candidacy
    is_candidate = score >= score_threshold or borderline_saved

    # Add rejection reasons if not a candidate
    notes = None
    if not is_candidate:
        notes = f"Score {score:.1f} below threshold {score_threshold}"
        reasons.append("below_threshold")

    # Determine target ID
    target_id = thread.root_tweet_id

    return CandidateDecision(
        target_id=target_id,
        target_type="thread",
        is_candidate=is_candidate,
        score=round(score, 2),
        reasons=reasons,
        notes=notes,
    )


def filter_thread_candidates(
    threads: list[ExpandedThread],
    settings: Settings,
    score_threshold: float | None = None,
) -> list[tuple[ExpandedThread, CandidateDecision]]:
    """Filter threads and return decisions.

    Args:
        threads: List of ExpandedThread to evaluate
        settings: Application settings (for cue_words)
        score_threshold: Optional override for threshold

    Returns:
        List of (thread, decision) tuples
    """
    if score_threshold is None:
        score_threshold = settings.candidate_score_threshold

    # Get cue words from settings, or use combined reference cue list
    cue_words = settings.cue_words
    if isinstance(cue_words, str):
        cue_words = [w.strip() for w in cue_words.split(",") if w.strip()]

    # Add strong and standard cues if not already present
    all_cues = set(cue_words)
    all_cues.update(STRONG_REFERENCE_CUES)
    all_cues.update(STANDARD_REFERENCE_CUES)
    all_cues.update(CONTEXT_CUES)
    cue_words = list(all_cues)

    results: list[tuple[ExpandedThread, CandidateDecision]] = []

    for thread in threads:
        decision = score_thread_candidate(thread, cue_words, score_threshold)
        results.append((thread, decision))

    return results
