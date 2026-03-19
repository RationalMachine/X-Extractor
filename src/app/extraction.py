"""OCR execution and rule-based reference extraction.

This module provides:
1. OCR execution for approved media candidates (pluggable backend)
2. Combined text assembly from tweet + quoted tweets + OCR
3. Deterministic rule-based reference extraction
4. Structured ReferenceExtraction output with confidence scoring

All extraction is rule-based (regex/pattern matching) - no LLM calls.
"""

from __future__ import annotations

import io
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx

from app.models import (
    ConfidenceTier,
    ExpandedThread,
    MediaCandidate,
    ReferenceExtraction,
    ReferenceType,
)


# =============================================================================
# OCR Backend Implementations
# =============================================================================

def download_image(url: str, timeout: int = 30) -> bytes | None:
    """Download image from URL.
    
    Args:
        url: Image URL to download
        timeout: Request timeout in seconds
        
    Returns:
        Image bytes if successful, None otherwise
    """
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.get(url)
            response.raise_for_status()
            return response.content
    except Exception:
        return None


def extract_text_with_tesseract(image_bytes: bytes) -> str:
    """Extract text from image using pytesseract.
    
    Args:
        image_bytes: Raw image bytes
        
    Returns:
        Extracted text (may be empty)
    """
    try:
        from PIL import Image
        import pytesseract
        
        # Load image from bytes
        image = Image.open(io.BytesIO(image_bytes))
        
        # Run OCR
        text = pytesseract.image_to_string(image)
        return text.strip()
    except ImportError:
        # pytesseract or PIL not installed
        return ""
    except Exception:
        # OCR failed (bad image, etc.)
        return ""


# =============================================================================
# OCR Backend Protocol
# =============================================================================


class OCRBackend(Protocol):
    """Protocol for OCR implementations.

    This allows pluggable OCR backends (Tesseract, cloud APIs, mock for testing).
    """

    def extract_text(self, media_candidate: MediaCandidate) -> tuple[str, list[str]]:
        """Extract text from a media candidate.

        Args:
            media_candidate: Media candidate to OCR

        Returns:
            Tuple of (extracted text, diagnostic reasons)
        """
        ...


class MockOCRBackend:
    """Mock OCR backend for testing and development.

    Returns predetermined text based on media_key or empty string.
    """

    def __init__(self, mock_results: dict[str, str] | None = None) -> None:
        """Initialize with optional mock results map.

        Args:
            mock_results: Dict mapping media_keys to extracted text
        """
        self.mock_results = mock_results or {}

    def extract_text(self, media_candidate: MediaCandidate) -> tuple[str, list[str]]:
        """Return mock text for the media candidate.

        Args:
            media_candidate: Media candidate to OCR

        Returns:
            Tuple of (extracted text, diagnostic reasons)
        """
        text = self.mock_results.get(media_candidate.media_key, "")
        reasons = ["mock_ocr_backend"]
        if not text:
            reasons.append("no_mock_result_configured")
        return text, reasons


class TesseractOCRBackend:
    """Real OCR backend using Tesseract via pytesseract.
    
    Downloads images from URLs and runs OCR. Requires pytesseract and Pillow.
    """

    def __init__(self, download_timeout: int = 30) -> None:
        """Initialize backend.
        
        Args:
            download_timeout: HTTP timeout for image downloads
        """
        self.download_timeout = download_timeout
        self._check_dependencies()
    
    def _check_dependencies(self) -> bool:
        """Check if required dependencies are installed.
        
        Returns:
            True if dependencies available
        """
        try:
            import pytesseract
            from PIL import Image
            return True
        except ImportError:
            return False

    def extract_text(self, media_candidate: MediaCandidate) -> tuple[str, list[str]]:
        """Download image and extract text.

        Args:
            media_candidate: Media candidate to OCR

        Returns:
            Tuple of (extracted text, diagnostic reasons)
        """
        reasons: list[str] = ["tesseract_ocr_backend"]
        
        # Check dependencies
        if not self._check_dependencies():
            reasons.append("error:pytesseract_or_pillow_not_installed")
            return "", reasons
        
        # Check for media URL
        if not media_candidate.media_url:
            reasons.append("error:no_media_url_available")
            return "", reasons
        
        # Download image
        reasons.append(f"downloading:{media_candidate.media_url[:60]}...")
        image_bytes = download_image(media_candidate.media_url, self.download_timeout)
        
        if not image_bytes:
            reasons.append("error:download_failed")
            return "", reasons
        
        reasons.append(f"downloaded:{len(image_bytes)}_bytes")
        
        # Run OCR
        text = extract_text_with_tesseract(image_bytes)
        
        if text:
            reasons.append(f"success:extracted_{len(text)}_chars")
        else:
            reasons.append("success:no_text_found_in_image")
        
        return text, reasons


class MistralOCRBackend:
    """Mistral OCR backend using Mistral's OCR API.
    
    Supports remote image URLs directly (no download needed).
    Requires MISTRAL_API_KEY environment variable or config.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "mistral-ocr-latest",
        base_url: str = "https://api.mistral.ai/v1",
        timeout: int = 60,
    ) -> None:
        """Initialize backend.
        
        Args:
            api_key: Mistral API key (falls back to config/env)
            model: Mistral OCR model name
            base_url: Mistral API base URL
            timeout: HTTP timeout for OCR requests
        """
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _get_api_key(self) -> str | None:
        """Get API key from instance or config."""
        if self.api_key:
            return self.api_key
        # Fall back to config
        try:
            from app.config import get_settings
            settings = get_settings()
            return settings.mistral_api_key
        except Exception:
            return None

    def extract_text(self, media_candidate: MediaCandidate) -> tuple[str, list[str]]:
        """Call Mistral OCR API to extract text from image.

        Args:
            media_candidate: Media candidate to OCR

        Returns:
            Tuple of (extracted text, diagnostic reasons)
        """
        reasons: list[str] = ["mistral_ocr_backend"]
        
        # Check API key
        api_key = self._get_api_key()
        if not api_key:
            reasons.append("error:missing_mistral_api_key")
            return "", reasons
        
        # Check media URL
        if not media_candidate.media_url:
            reasons.append("error:missing_media_url")
            return "", reasons
        
        reasons.append(f"model:{self.model}")
        reasons.append(f"media_url_present:{media_candidate.media_url[:50]}...")
        
        # Call Mistral OCR API
        try:
            response = self._call_ocr_api(media_candidate.media_url, api_key)
            
            if response is None:
                reasons.append("error:mistral_request_failed")
                return "", reasons
            
            # Extract text from response
            text = self._extract_text_from_response(response)
            
            if text:
                reasons.append(f"success:extracted_{len(text)}_chars")
            else:
                reasons.append("success:no_text_in_response")
            
            return text, reasons
            
        except Exception as e:
            reasons.append(f"error:mistral_exception:{type(e).__name__}")
            return "", reasons

    def _call_ocr_api(self, image_url: str, api_key: str) -> dict[str, Any] | None:
        """Call Mistral OCR API with image URL.
        
        Args:
            image_url: URL of the image to OCR
            api_key: Mistral API key
            
        Returns:
            API response dict or None on failure
        """
        url = f"{self.base_url}/ocr"
        
        payload = {
            "model": self.model,
            "document": {
                "type": "image_url",
                "image_url": image_url,
            }
        }
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as e:
            # API returned error status
            return None
        except Exception:
            return None

    def _extract_text_from_response(self, response: dict[str, Any]) -> str:
        """Extract text from Mistral OCR API response.
        
        Mistral OCR returns a structured response with pages.
        Each page has markdown content.
        
        Args:
            response: API response dict
            
        Returns:
            Combined text from all pages
        """
        try:
            pages = response.get("pages", [])
            if not pages:
                return ""
            
            # Extract markdown from each page
            texts: list[str] = []
            for page in pages:
                markdown = page.get("markdown", "")
                if markdown:
                    texts.append(markdown)
            
            return "\n\n".join(texts)
        except Exception:
            return ""


# =============================================================================
# Combined Text Assembly
# =============================================================================


def build_combined_text(
    thread: ExpandedThread,
    ocr_results: dict[str, dict[str, Any]],
    include_ocr: bool = True,
) -> str:
    """Build combined text from thread tweets, quoted tweets, and OCR.

    Assembly order:
    1. Thread tweets (chronological)
    2. Quoted tweets
    3. OCR text from media (if enabled and available)

    Args:
        thread: ExpandedThread with tweets and quoted tweets
        ocr_results: Mapping of media_key to OCR result dict
        include_ocr: Whether to include OCR text

    Returns:
        Combined text with clear section separators
    """
    parts: list[str] = []

    # 1. Thread tweets (chronological order)
    sorted_tweets = sorted(thread.tweets, key=lambda t: t.created_at)
    for tweet in sorted_tweets:
        if tweet.full_text.strip():
            parts.append(tweet.full_text.strip())

    # 2. Quoted tweets
    if thread.quoted_tweets:
        for quoted in thread.quoted_tweets:
            if quoted.full_text and quoted.full_text.strip():
                parts.append(f"[Quoted]: {quoted.full_text.strip()}")

    # 3. OCR results (from media in the thread)
    if include_ocr and ocr_results:
        ocr_parts: list[str] = []
        for media_key, result in ocr_results.items():
            ocr_text = result.get("text", "")
            if ocr_text.strip():
                ocr_parts.append(f"[OCR {media_key}]: {ocr_text.strip()}")
        if ocr_parts:
            parts.extend(ocr_parts)

    return "\n\n".join(parts)


# =============================================================================
# Rule-Based Reference Extraction
# =============================================================================

# Book title patterns (common phrases that indicate book references)
BOOK_CUE_PHRASES = [
    # "reading 'Title' by Author" pattern - author stops at punctuation or end
    r"reading\s+['\"](.+?)['\"]\s+by\s+([A-Z][\w\s]+?)(?:\s+(?:on|at|for|from|https?://)|[,.;]|$)",
    # "book called/titled 'Title'" pattern - just the title
    r"book\s+(?:called|titled)\s+['\"](.+?)['\"](?:\s|$|[,.])",
    # "'Title' by Author is a book" pattern
    r"['\"](.+?)['\"]\s+by\s+([A-Z][\w\s]+?)(?:\s+is\s+(?:a\s+)?book|$)",
]

# Academic paper/article patterns
PAPER_CUE_PHRASES = [
    r"paper\s+(?:by|from)\s+([A-Z][^,.]+?)(?:[,.]|\son|$)",
    r"study\s+(?:by|from)\s+([A-Z][^,.]+?)(?:[,.]|\son|$)",
    r"article\s+(?:by|from)\s+([A-Z][^,.]+?)(?:[,.]|\son|$)",
]

# OCR Article screenshot patterns
# These patterns extract references from article screenshots (news, substack, etc.)

# Publication mastheads - ALL CAPS publication names at start of line
OCR_PUBLICATION_MASTHEADS = [
    r"^THE\s+(?:NEW\s+YORK\s+TIMES|TIMES\s+OF\s+ISRAEL|WASHINGTON\s+POST|GUARDIAN|ECONOMIST)$",
    r"^REUTERS$",
    r"^ASSOCIATED\s+PRESS$",
    r"^BBC\s+NEWS$",
    r"^CNN$",
    r"^AL\s+JAZEERA$",
    r"^WALL\s+STREET\s+JOURNAL$",
    r"^ATLANTIC$",
    r"^NEW\s+YORKER$",
]

# Article header patterns for OCR text
# Pattern: Title line followed by author/metadata line
# Title: starts with capital, 10-120 chars, no newlines
TITLE_LINE_PATTERN = r"^([A-Z][^\n]{10,120})$"
# Author after "By": "By Author Name" or "By Author Name · Date"
BY_AUTHOR_PATTERN = r"^[Bb]y\s+([A-Z][A-Za-z\.]+?)(?:\s+[·|•]\s+|\s*$)"
# Author with date separator: "Author Name · Mar 15, 2026"
AUTHOR_DATE_PATTERN = r"^([A-Z][A-Za-z\.]+?)\s+[·•\-–|]\s+(?:\w+\s+)?\d{1,2},?\s+(?:20)?\d{2}"

# URL patterns for reference extraction
URL_DOMAINS_ACADEMIC = [
    "jstor.org",
    "doi.org",
    "arxiv.org",
    "ssrn.com",
    "pubmed",
    "ncbi.nlm.nih.gov",
    "academia.edu",
    "researchgate.net",
    "muse.jhu.edu",
    "cambridge.org",
    "oxford",
    "springer",
    "ieee.org",
    "acm.org",
]

URL_DOMAINS_NEWS = [
    "nytimes.com",
    "washingtonpost.com",
    "guardian",
    "economist.com",
    "atlantic.com",
    "newyorker.com",
    "substack.com",
    "medium.com",
    "blog",
]

URL_DOMAINS_BOOKS = [
    "amazon.com",
    "goodreads.com",
    "books.google.com",
    "press.",
    "universitypress",
    "catalog",
]

# X domains to exclude (not external references)
X_DOMAINS = ["twitter.com", "x.com", "t.co"]


@dataclass
class ExtractedReference:
    """Intermediate extraction result before building ReferenceExtraction."""

    reference_type: ReferenceType
    title_candidate: str | None = None
    author_candidate: str | None = None
    source_candidate: str | None = None
    extracted_urls: list[str] = None  # type: ignore[assignment]
    evidence_signals: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.extracted_urls is None:
            self.extracted_urls = []
        if self.evidence_signals is None:
            self.evidence_signals = []


def is_x_internal_url(url: str) -> bool:
    """Check if URL is an X/Twitter internal link (not a true external reference).

    Args:
        url: URL to check

    Returns:
        True if this is an X internal link
    """
    url_lower = url.lower()

    # Direct X domain checks
    for domain in X_DOMAINS:
        if domain in url_lower:
            return True

    # Photo/media links
    if "/photo/" in url_lower:
        return True

    # Status/tweet links (but not if they look like external article links)
    if "/status/" in url_lower and not any(
        ext in url_lower for ext in [".pdf", ".html", "/article/", "/paper/"]
    ):
        return True

    return False


def classify_url_domain(url: str) -> tuple[ReferenceType, str]:
    """Classify a URL by its domain for reference type inference.

    Args:
        url: URL to classify

    Returns:
        Tuple of (reference_type, evidence_signal)
    """
    url_lower = url.lower()
    parsed = urlparse(url_lower)
    domain = parsed.netloc.lower()

    # Check academic domains
    for acad_domain in URL_DOMAINS_ACADEMIC:
        if acad_domain in domain:
            return ReferenceType.PAPER, f"academic_domain:{acad_domain}"

    # Check book domains
    for book_domain in URL_DOMAINS_BOOKS:
        if book_domain in domain:
            return ReferenceType.BOOK, f"book_domain:{book_domain}"

    # Check news/article domains
    for news_domain in URL_DOMAINS_NEWS:
        if news_domain in domain:
            return ReferenceType.ARTICLE, f"news_domain:{news_domain}"

    # Default to link type
    return ReferenceType.LINK, f"external_domain:{domain}"


def extract_urls_from_text(text: str) -> list[str]:
    """Extract URLs from text using regex.

    Args:
        text: Text to search for URLs

    Returns:
        List of found URLs
    """
    # Simple URL pattern
    url_pattern = r'https?://[^\s<>"\')\]]+(?:[^\s<>"\')\].,;!?])'
    urls = re.findall(url_pattern, text)
    return urls


def extract_book_references(text: str) -> list[ExtractedReference]:
    """Extract book references from text using patterns.

    Args:
        text: Text to search

    Returns:
        List of extracted book references
    """
    references: list[ExtractedReference] = []

    for pattern in BOOK_CUE_PHRASES:
        matches = re.finditer(pattern, text, re.IGNORECASE)
        for match in matches:
            groups = match.groups()
            if len(groups) >= 1:
                title = groups[0].strip()
                # Clean up title
                title = re.sub(r'["\']', '', title)

                # Check if author is also captured (2+ groups)
                author: str | None = None
                if len(groups) >= 2 and groups[1]:
                    author = groups[1].strip()
                    author = re.sub(r'["\']', '', author)
                    # Clean up - stop at URLs or if too short
                    if len(author) <= 1 or author.lower().startswith("http"):
                        author = None
                    else:
                        # Truncate author at URL-like patterns
                        author = re.split(r'\s+(?:https?://|www\.)', author)[0].strip()

                if len(title) > 2:
                    ref = ExtractedReference(
                        reference_type=ReferenceType.BOOK,
                        title_candidate=title,
                        author_candidate=author,
                        evidence_signals=["book_cue_phrase_match"],
                    )
                    references.append(ref)

    return references


def extract_author_mentions(text: str) -> list[str]:
    """Extract author name mentions from academic-style citations.

    Looks for patterns like "Author et al.", "Author (2023)", "Author and Colleague".

    Args:
        text: Text to search

    Returns:
        List of extracted author names
    """
    authors: list[str] = []

    # Pattern: Name et al.
    et_al_pattern = r"([A-Z][a-z]+(?:\s+[A-Z]\.?)?)\s+et\s+al\."
    for match in re.finditer(et_al_pattern, text):
        authors.append(match.group(1))

    # Pattern: Name (Year)
    year_pattern = r"([A-Z][a-z]+(?:\s+[A-Z]\.?)?)\s*\(\d{4}[a-z]?\)"
    for match in re.finditer(year_pattern, text):
        authors.append(match.group(1))

    # Pattern: Name and Name
    and_pattern = r"([A-Z][a-z]+)\s+and\s+([A-Z][a-z]+)"
    for match in re.finditer(and_pattern, text):
        authors.append(match.group(1))
        authors.append(match.group(2))

    return list(set(authors))  # Deduplicate


def extract_academic_citations(text: str) -> list[ExtractedReference]:
    """Extract academic paper citations from text.

    Args:
        text: Text to search

    Returns:
        List of extracted paper references
    """
    references: list[ExtractedReference] = []

    # Look for patterns with volume/issue numbers
    vol_pattern = r"(?:[Vv]ol\.?\s*\d+|[Vv]olume\s*\d+)"
    pp_pattern = r"(?:pp?\.?\s*\d+[-–]\d+|pages?\s*\d+)"

    has_vol = re.search(vol_pattern, text)
    has_pp = re.search(pp_pattern, text)

    if has_vol or has_pp:
        # Extract authors
        authors = extract_author_mentions(text)

        # Look for journal name before volume
        journal_pattern = r"([A-Z][^.]+?)(?:,\s*|\s+)" + vol_pattern
        journal_match = re.search(journal_pattern, text)
        journal_name = journal_match.group(1).strip() if journal_match else None

        signals = ["academic_citation_format"]
        if has_vol:
            signals.append("has_volume_number")
        if has_pp:
            signals.append("has_page_numbers")

        ref = ExtractedReference(
            reference_type=ReferenceType.PAPER,
            author_candidate=authors[0] if authors else None,
            source_candidate=journal_name,
            evidence_signals=signals,
        )
        references.append(ref)

    # Paper/article cue phrases
    for pattern in PAPER_CUE_PHRASES:
        matches = re.finditer(pattern, text, re.IGNORECASE)
        for match in matches:
            author = match.group(1).strip() if match.groups() else None
            if author and len(author) > 1:
                ref = ExtractedReference(
                    reference_type=ReferenceType.PAPER,
                    author_candidate=author,
                    evidence_signals=["paper_cue_phrase_match"],
                )
                references.append(ref)

    return references


def extract_ocr_article_references(ocr_text: str) -> list[ExtractedReference]:
    """Extract article references from OCR text (screenshots of articles).
    
    Handles patterns common in article screenshots:
    - Publication mastheads (THE TIMES OF ISRAEL, etc.)
    - Title + author/date header patterns
    - Article metadata lines
    
    Args:
        ocr_text: OCR-extracted text from article screenshots
        
    Returns:
        List of extracted article references
    """
    if not ocr_text or not ocr_text.strip():
        return []
    
    references: list[ExtractedReference] = []
    lines = [l.strip() for l in ocr_text.split('\n') if l.strip()]
    
    # Look for publication mastheads
    publication_name: str | None = None
    for line in lines[:5]:  # Check first few lines
        line_upper = line.upper()
        # Direct match against known patterns
        for pattern in OCR_PUBLICATION_MASTHEADS:
            if re.match(pattern, line_upper, re.IGNORECASE):
                publication_name = line.strip()
                break
        # Generic ALL CAPS masthead detection (at least 3 words, all caps)
        if not publication_name:
            if len(line) > 5 and line_upper == line and ' ' in line:
                words = line.split()
                if len(words) >= 2 and all(w.isalpha() for w in words):
                    publication_name = line.strip()
    
    # Look for title + author patterns in header area (first 10 lines)
    header_lines = lines[:10]
    for i, line in enumerate(header_lines):
        # Look for title-like lines: reasonable length, starts with capital, no URL
        if len(line) < 15 or len(line) > 120:
            continue
        if not line[0].isupper():
            continue
        if 'http' in line.lower():
            continue
        if line.isupper():  # Skip all-caps (likely masthead)
            continue
            
        title_candidate = line.strip()
        author_candidate: str | None = None
        
        # Check next 2 lines for author patterns
        for next_line in header_lines[i+1:i+3]:
            next_line = next_line.strip()
            
            # Pattern: "By Author Name" or "By Author Name · Date"
            by_match = re.match(r'^[Bb]y\s+([A-Z][A-Za-z\.]+?)(?:\s+[·|•\-–]\s+|\s*$)', next_line)
            if by_match:
                author_candidate = by_match.group(1).strip()
                break
            
            # Pattern: "Author Name · Mar 15, 2026" or "Author Name | Date"
            author_date_match = re.match(r'^([A-Z][A-Za-z\.]+?)\s+[·|•\-–|]\s+\w+\s+\d{1,2}', next_line)
            if author_date_match:
                author_candidate = author_date_match.group(1).strip()
                break
            
            # Pattern: Just "Author Name" on its own line (no date separator)
            # Only if it looks like a name (2-3 words, all title case)
            if re.match(r'^[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}$', next_line):
                author_candidate = next_line
                break
        
        # Create reference if we found a title and optionally author/publication
        if title_candidate and (author_candidate or publication_name):
            signals = ["ocr_article_header_pattern"]
            if publication_name:
                signals.append("ocr_publication_masthead")
            
            ref = ExtractedReference(
                reference_type=ReferenceType.ARTICLE,
                title_candidate=title_candidate,
                author_candidate=author_candidate,
                source_candidate=publication_name,
                evidence_signals=signals,
            )
            references.append(ref)
            # Only extract one article per OCR text
            break
    
    # If we found a masthead but no title/author, still create a weak reference
    # This catches cases where the screenshot shows source but title is truncated
    if publication_name and not references:
        # Only if there's substantial body text suggesting an article
        body_text = '\n'.join(lines[2:])  # Skip first 2 lines (likely masthead)
        if len(body_text) > 100 and len(lines) > 3:
            ref = ExtractedReference(
                reference_type=ReferenceType.ARTICLE,
                source_candidate=publication_name,
                evidence_signals=["ocr_publication_masthead", "ocr_article_body_detected"],
            )
            references.append(ref)
    
    return references


def extract_url_references(text: str) -> list[ExtractedReference]:
    """Extract references from URLs in text.

    Args:
        text: Text to search for URLs

    Returns:
        List of references inferred from URLs
    """
    references: list[ExtractedReference] = []

    urls = extract_urls_from_text(text)

    for url in urls:
        # Skip X internal links
        if is_x_internal_url(url):
            continue

        ref_type, signal = classify_url_domain(url)

        ref = ExtractedReference(
            reference_type=ref_type,
            extracted_urls=[url],
            evidence_signals=[signal],
        )
        references.append(ref)

    return references


def calculate_confidence(
    ref: ExtractedReference,
    has_ocr: bool = False,
) -> tuple[ConfidenceTier, float]:
    """Calculate confidence tier and score for an extraction.

    Scoring factors:
    - Has title: +0.3
    - Has author: +0.2
    - Has source: +0.2
    - Has URL: +0.2
    - Multiple evidence signals: +0.1 per signal (max 0.3)
    - Has OCR text: +0.1

    Args:
        ref: Extracted reference
        has_ocr: Whether OCR text contributed to this extraction

    Returns:
        Tuple of (confidence_tier, confidence_score)
    """
    score = 0.0

    if ref.title_candidate:
        score += 0.3
    if ref.author_candidate:
        score += 0.2
    if ref.source_candidate:
        score += 0.2
    if ref.extracted_urls:
        score += 0.2

    # Evidence signals bonus (max 0.3)
    signal_bonus = min(len(ref.evidence_signals) * 0.1, 0.3)
    score += signal_bonus

    if has_ocr:
        score += 0.1

    # Cap at 1.0
    score = min(score, 1.0)

    # Determine tier
    if score >= 0.7:
        tier = ConfidenceTier.HIGH
    elif score >= 0.4:
        tier = ConfidenceTier.MEDIUM
    else:
        tier = ConfidenceTier.LOW

    return tier, round(score, 2)


def merge_references(refs: list[ExtractedReference]) -> list[ExtractedReference]:
    """Merge references that appear to be the same.

    Simple heuristic: merge if they share an author or URL.

    Args:
        refs: List of extracted references

    Returns:
        Deduplicated/merged list
    """
    if len(refs) <= 1:
        return refs

    merged: list[ExtractedReference] = []
    used: set[int] = set()

    for i, ref1 in enumerate(refs):
        if i in used:
            continue

        # Try to merge with similar refs
        for j, ref2 in enumerate(refs[i + 1:], start=i + 1):
            if j in used:
                continue

            should_merge = False

            # Same author
            if ref1.author_candidate and ref2.author_candidate:
                if ref1.author_candidate.lower() == ref2.author_candidate.lower():
                    should_merge = True

            # Same URL
            if ref1.extracted_urls and ref2.extracted_urls:
                if set(ref1.extracted_urls) & set(ref2.extracted_urls):
                    should_merge = True

            if should_merge:
                # Merge evidence signals
                combined_signals = list(set(ref1.evidence_signals + ref2.evidence_signals))
                ref1.evidence_signals = combined_signals

                # Fill in missing fields from ref2
                if not ref1.title_candidate and ref2.title_candidate:
                    ref1.title_candidate = ref2.title_candidate
                if not ref1.author_candidate and ref2.author_candidate:
                    ref1.author_candidate = ref2.author_candidate
                if not ref1.source_candidate and ref2.source_candidate:
                    ref1.source_candidate = ref2.source_candidate
                if not ref1.extracted_urls:
                    ref1.extracted_urls = ref2.extracted_urls
                else:
                    ref1.extracted_urls = list(set(ref1.extracted_urls + ref2.extracted_urls))

                used.add(j)

        merged.append(ref1)
        used.add(i)

    return merged


def extract_references_from_text(
    text: str,
    source_tweet_id: str,
    conversation_id: str,
    ocr_text: str | None = None,
) -> list[ReferenceExtraction]:
    """Extract all references from combined text using rule-based patterns.

    Args:
        text: Combined text to analyze
        source_tweet_id: ID of the source tweet
        conversation_id: Thread identifier
        ocr_text: Optional OCR text for confidence boost

    Returns:
        List of ReferenceExtraction objects
    """
    if not text.strip():
        return []

    has_ocr = bool(ocr_text and ocr_text.strip())

    # Collect all extractions
    all_refs: list[ExtractedReference] = []

    # Book extractions
    book_refs = extract_book_references(text)
    all_refs.extend(book_refs)

    # Academic citations
    paper_refs = extract_academic_citations(text)
    all_refs.extend(paper_refs)

    # URL-based references
    url_refs = extract_url_references(text)
    all_refs.extend(url_refs)

    # If OCR text provided, also scan that separately for additional signals
    if has_ocr:
        ocr_books = extract_book_references(ocr_text)  # type: ignore[arg-type]
        for ref in ocr_books:
            ref.evidence_signals.append("from_ocr_text")
        all_refs.extend(ocr_books)

        ocr_papers = extract_academic_citations(ocr_text)  # type: ignore[arg-type]
        for ref in ocr_papers:
            ref.evidence_signals.append("from_ocr_text")
        all_refs.extend(ocr_papers)
        
        # OCR article screenshot patterns (news, substack, etc.)
        ocr_articles = extract_ocr_article_references(ocr_text)  # type: ignore[arg-type]
        for ref in ocr_articles:
            ref.evidence_signals.append("from_ocr_screenshot")
        all_refs.extend(ocr_articles)

    # Merge duplicates
    merged_refs = merge_references(all_refs)

    # Build final ReferenceExtraction objects
    results: list[ReferenceExtraction] = []

    for ref in merged_refs:
        tier, score = calculate_confidence(ref, has_ocr)

        # Build short note
        note_parts: list[str] = []
        if ref.title_candidate:
            note_parts.append(f"Title: {ref.title_candidate}")
        if ref.author_candidate:
            note_parts.append(f"Author: {ref.author_candidate}")
        if ref.source_candidate:
            note_parts.append(f"Source: {ref.source_candidate}")

        short_note = "; ".join(note_parts) if note_parts else None

        extraction = ReferenceExtraction(
            source_tweet_id=source_tweet_id,
            conversation_id=conversation_id,
            reference_type=ref.reference_type,
            title_candidate=ref.title_candidate,
            author_candidate=ref.author_candidate,
            source_candidate=ref.source_candidate,
            extracted_urls=ref.extracted_urls,
            ocr_text=ocr_text if has_ocr else None,
            combined_text=text[:1000] if text else None,  # Truncate for storage
            confidence_tier=tier,
            confidence_score=score,
            evidence_signals=ref.evidence_signals,
            short_note=short_note,
        )
        results.append(extraction)

    return results


# =============================================================================
# High-Level Pipeline Functions
# =============================================================================


def select_default_ocr_backend() -> OCRBackend:
    """Select the best available OCR backend automatically.
    
    Selection order:
    1. Mistral OCR if MISTRAL_API_KEY is configured
    2. Tesseract OCR if pytesseract/Pillow are installed
    3. Mock OCR as final fallback
    
    Returns:
        Configured OCRBackend instance
    """
    # Check for Mistral API key first (preferred real backend)
    try:
        from app.config import get_settings
        settings = get_settings()
        if settings.mistral_api_key:
            return MistralOCRBackend(
                api_key=settings.mistral_api_key,
                model=settings.mistral_ocr_model,
                base_url=settings.mistral_api_base_url,
            )
    except Exception:
        pass
    
    # Try Tesseract as second choice
    tesseract = TesseractOCRBackend()
    if tesseract._check_dependencies():
        return tesseract
    
    # Fallback to Mock
    return MockOCRBackend()


def execute_ocr_for_candidates(
    candidates: list[MediaCandidate],
    ocr_backend: OCRBackend | None = None,
    max_ocr: int = 50,
) -> dict[str, dict[str, Any]]:
    """Execute OCR for approved media candidates.

    Args:
        candidates: List of MediaCandidate (only those with should_run_ocr=True will be processed)
        ocr_backend: OCR backend to use (defaults to Mistral if configured, then Tesseract, then Mock)
        max_ocr: Maximum number of OCR operations to perform

    Returns:
        Mapping of media_key to OCR result dict with keys:
        - "text": Extracted OCR text
        - "reasons": List of diagnostic reasons
    """
    # Auto-select backend if not provided
    if ocr_backend is None:
        ocr_backend = select_default_ocr_backend()

    ocr_results: dict[str, dict[str, Any]] = {}
    ocr_count = 0

    for candidate in candidates:
        if not candidate.should_run_ocr:
            continue

        if ocr_count >= max_ocr:
            break

        # Run OCR via backend
        extracted_text, reasons = ocr_backend.extract_text(candidate)
        
        ocr_results[candidate.media_key] = {
            "text": extracted_text,
            "reasons": reasons,
            "media_url": candidate.media_url,
        }
        ocr_count += 1

    return ocr_results


def extract_references_for_thread(
    thread: ExpandedThread,
    media_candidates: list[MediaCandidate],
    ocr_backend: OCRBackend | None = None,
    max_ocr_per_thread: int = 10,
) -> list[ReferenceExtraction]:
    """Extract references from a thread with OCR support.

    This is the main entry point for reference extraction from a thread.

    Args:
        thread: ExpandedThread to analyze
        media_candidates: Media candidates from this thread
        ocr_backend: OCR backend to use
        max_ocr_per_thread: Max OCR operations for this thread

    Returns:
        List of ReferenceExtraction objects
    """
    # Filter to candidates for this thread
    thread_candidates = [
        c for c in media_candidates
        if c.owner_tweet_id in {t.tweet_id for t in thread.tweets}
        and c.should_run_ocr
    ]

    # Execute OCR
    ocr_results = execute_ocr_for_candidates(
        thread_candidates,
        ocr_backend=ocr_backend,
        max_ocr=max_ocr_per_thread,
    )

    # Build combined text
    combined_text = build_combined_text(thread, ocr_results, include_ocr=True)

    # Collect all OCR text
    all_ocr_text = None
    if ocr_results:
        ocr_texts = [r.get("text", "") for r in ocr_results.values() if r.get("text")]
        if ocr_texts:
            all_ocr_text = "\n".join(ocr_texts)

    # Extract references
    references = extract_references_from_text(
        text=combined_text,
        source_tweet_id=thread.root_tweet_id,
        conversation_id=thread.root_conversation_id,
        ocr_text=all_ocr_text,
    )

    return references
