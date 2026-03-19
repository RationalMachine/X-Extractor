"""Pydantic models for X reference extraction.

This module defines the core data contracts used throughout the pipeline:
- RawTweet: Normalized X API post representation
- ExpandedThread: Bounded conversation unit
- CandidateDecision: Gating decisions for processing
- MediaCandidate: OCR candidates with scoring
- ReferenceExtraction: Final structured extraction output
- RunMetrics: Operational metrics per run
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class ReferenceType(str, Enum):
    """Types of references that can be extracted."""

    BOOK = "book"
    ARTICLE = "article"
    LINK = "link"
    PAPER = "paper"
    UNKNOWN = "unknown"


class ConfidenceTier(str, Enum):
    """Confidence levels for extractions."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class RawTweet(BaseModel):
    """Normalized representation of one X post after API parsing.

    This model serves as the canonical representation of a tweet after
    initial API response normalization. It handles quote tweets, replies,
    media attachments, and engagement metrics.

    Attributes:
        tweet_id: Unique identifier for the tweet
        conversation_id: Thread/conversation identifier
        author_handle: Username without @ (e.g., "username")
        created_at: UTC timestamp of creation
        full_text: Complete tweet text content
        lang: ISO language code if detected
        is_reply: Whether this is a reply to another tweet
        in_reply_to_tweet_id: Parent tweet ID if reply
        in_reply_to_user_handle: Parent tweet author if reply
        is_quote_tweet: Whether this quotes another tweet
        quoted_tweet_id: Quoted tweet ID if applicable
        has_media: Whether attachments exist
        media_keys: X media identifiers
        media_types: Types of media (photo, video, etc.)
        urls: Extracted URLs from text
        like_count: Number of likes
        repost_count: Number of reposts/retweets
        reply_count: Number of replies
        quote_count: Number of quote tweets
        raw_source: Original API response for debugging
    """

    tweet_id: str = Field(..., description="Unique tweet identifier")
    conversation_id: str = Field(..., description="Thread/conversation identifier")
    author_handle: str = Field(..., description="Username without @ symbol")
    created_at: datetime = Field(..., description="UTC timestamp of tweet creation")
    full_text: str = Field(..., description="Complete tweet text content")
    lang: str | None = Field(default=None, description="ISO language code")
    is_reply: bool = Field(default=False, description="Whether this is a reply")
    in_reply_to_tweet_id: str | None = Field(
        default=None, description="Parent tweet ID if reply"
    )
    in_reply_to_user_handle: str | None = Field(
        default=None, description="Parent tweet author if reply"
    )
    is_quote_tweet: bool = Field(default=False, description="Whether this quotes another tweet")
    quoted_tweet_id: str | None = Field(default=None, description="Quoted tweet ID if applicable")
    has_media: bool = Field(default=False, description="Whether media attachments exist")
    media_keys: list[str] = Field(default_factory=list, description="X media identifiers")
    media_types: list[str] = Field(default_factory=list, description="Types of attached media")
    media_urls: list[str | None] = Field(
        default_factory=list, description="Direct URLs to media files"
    )
    urls: list[str] = Field(default_factory=list, description="URLs extracted from text")
    like_count: int = Field(default=0, ge=0, description="Number of likes")
    repost_count: int = Field(default=0, ge=0, description="Number of reposts")
    reply_count: int = Field(default=0, ge=0, description="Number of replies")
    quote_count: int = Field(default=0, ge=0, description="Number of quote tweets")
    raw_source: dict[str, Any] | None = Field(
        default=None, description="Original API response for debugging"
    )

    @field_validator("full_text", "author_handle")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        """Remove surrounding whitespace from text fields."""
        return v.strip()

    @model_validator(mode="after")
    def normalize_linkage_fields(self) -> "RawTweet":
        """Normalize quote and reply linkage fields.

        Ensures consistency: if is_quote_tweet is False, quoted_tweet_id is None.
        Similarly for reply fields.
        """
        if not self.is_quote_tweet:
            self.quoted_tweet_id = None
        if not self.is_reply:
            self.in_reply_to_tweet_id = None
            self.in_reply_to_user_handle = None
        return self

    def __str__(self) -> str:
        """Short string representation for logging."""
        text_preview = self.full_text[:50] + "..." if len(self.full_text) > 50 else self.full_text
        return f"RawTweet({self.tweet_id} by @{self.author_handle}: {text_preview})"


class QuotedTweetRef(BaseModel):
    """Lightweight reference to an expanded quoted tweet.

    When a tweet quotes another, we may fetch the quoted content.
    This model holds the essential extracted information without
    the full recursion of nested quotes.

    Attributes:
        tweet_id: Quoted tweet's unique identifier
        author_handle: Quoted tweet's author
        full_text: Quoted tweet's text content
        has_media: Whether quoted tweet has media
        media_types: Types of media in quoted tweet
        urls: URLs found in quoted tweet
    """

    tweet_id: str = Field(..., description="Quoted tweet identifier")
    author_handle: str | None = Field(default=None, description="Quoted tweet author")
    full_text: str | None = Field(default=None, description="Quoted tweet text")
    has_media: bool = Field(default=False, description="Whether quoted tweet has media")
    media_types: list[str] = Field(default_factory=list, description="Media types in quoted tweet")
    urls: list[str] = Field(default_factory=list, description="URLs in quoted tweet")

    @field_validator("full_text", "author_handle")
    @classmethod
    def strip_optional_whitespace(cls, v: str | None) -> str | None:
        """Remove surrounding whitespace from optional text fields."""
        if v is not None:
            return v.strip()
        return v


class ExpandedThread(BaseModel):
    """Bounded conversation unit for processing.

    Represents a thread (conversation) that has been expanded to include
    multiple related tweets. The expansion is bounded by depth limits
    to prevent infinite recursion on viral threads.

    Attributes:
        root_conversation_id: The conversation identifier
        root_tweet_id: The initial tweet in this thread
        tweets: All tweets in the thread (includes root + replies)
        quoted_tweets: Quoted tweets that were expanded separately
        expansion_depth: How many levels deep we expanded
        expansion_reason_flags: Why this thread was expanded
    """

    root_conversation_id: str = Field(..., description="Conversation identifier")
    root_tweet_id: str = Field(..., description="Initial tweet in thread")
    tweets: list[RawTweet] = Field(..., description="All tweets in thread")
    quoted_tweets: list[QuotedTweetRef] = Field(
        default_factory=list, description="Expanded quoted tweets"
    )
    expansion_depth: int = Field(default=0, ge=0, description="Expansion depth levels")
    expansion_reason_flags: list[str] = Field(
        default_factory=list, description="Reasons for expansion"
    )

    @model_validator(mode="after")
    def validate_non_empty_tweets(self) -> "ExpandedThread":
        """Ensure at least one tweet is present in the thread."""
        if not self.tweets:
            raise ValueError("ExpandedThread must contain at least one tweet")
        return self

    def all_text_parts(self) -> list[str]:
        """Return all text content from tweets and quoted tweets.

        Returns:
            List of text strings in chronological order (tweets first,
            then quoted tweets).
        """
        texts: list[str] = []
        for tweet in sorted(self.tweets, key=lambda t: t.created_at):
            texts.append(tweet.full_text)
        for quoted in self.quoted_tweets:
            if quoted.full_text:
                texts.append(quoted.full_text)
        return texts

    def all_urls(self) -> list[str]:
        """Return all URLs found in thread and quoted tweets.

        Returns:
            Combined list of unique URLs.
        """
        urls: set[str] = set()
        for tweet in self.tweets:
            urls.update(tweet.urls)
        for quoted in self.quoted_tweets:
            urls.update(quoted.urls)
        return sorted(urls)

    def combined_text(self) -> str:
        """Return all text concatenated with separators.

        This is useful for downstream text analysis and extraction.

        Returns:
            Concatenated text with newlines between sources.
        """
        parts = self.all_text_parts()
        return "\n\n".join(parts)


class CandidateDecision(BaseModel):
    """Records whether a tweet/thread is worth further processing.

    The gating layer produces these decisions to filter out low-value
    content before expensive operations (OCR, LLM calls).

    Attributes:
        target_id: Tweet or conversation ID being evaluated
        target_type: Whether this is a single tweet or full thread
        is_candidate: Whether to proceed with processing
        score: Numerical score (higher = more promising)
        reasons: List of factors contributing to decision
        notes: Optional human-readable explanation
    """

    target_id: str = Field(..., description="Tweet or conversation ID")
    target_type: Literal["tweet", "thread"] = Field(
        ..., description="Type of target being evaluated"
    )
    is_candidate: bool = Field(..., description="Whether to process this target")
    score: float = Field(..., ge=0, description="Candidate score (higher = better)")
    reasons: list[str] = Field(default_factory=list, description="Decision factors")
    notes: str | None = Field(default=None, description="Human-readable notes")

    @field_validator("notes")
    @classmethod
    def strip_notes(cls, v: str | None) -> str | None:
        """Remove surrounding whitespace from notes."""
        if v is not None:
            return v.strip()
        return v


class MediaCandidate(BaseModel):
    """One media item that may or may not deserve OCR.

    Media items (images) are pre-scored before expensive OCR operations.
    This model captures the scoring and decision.

    Attributes:
        owner_tweet_id: Tweet containing this media
        media_key: X media identifier
        media_type: Type of media (photo, etc.)
        media_url: Direct URL to media if available
        width: Image width in pixels
        height: Image height in pixels
        text_density_score: Estimated text density (0-1)
        line_regularity_score: How regular the text lines appear (0-1)
        document_likelihood_score: Likelihood of being a document (0-1)
        should_run_ocr: Final decision on OCR
        decision_reasons: Factors contributing to OCR decision
    """

    owner_tweet_id: str = Field(..., description="Tweet containing this media")
    media_key: str = Field(..., description="X media identifier")
    media_type: str = Field(..., description="Type of media")
    media_url: str | None = Field(default=None, description="Direct URL to media")
    width: int | None = Field(default=None, gt=0, description="Image width in pixels")
    height: int | None = Field(default=None, gt=0, description="Image height in pixels")
    text_density_score: float | None = Field(
        default=None, ge=0, le=1, description="Estimated text density (0-1)"
    )
    line_regularity_score: float | None = Field(
        default=None, ge=0, le=1, description="Text line regularity (0-1)"
    )
    document_likelihood_score: float | None = Field(
        default=None, ge=0, le=1, description="Document likelihood (0-1)"
    )
    should_run_ocr: bool = Field(default=False, description="Whether to run OCR")
    decision_reasons: list[str] = Field(default_factory=list, description="Decision factors")

    @property
    def aspect_ratio(self) -> float | None:
        """Calculate aspect ratio if dimensions available.

        Returns:
            Width/height ratio, or None if dimensions unknown.
        """
        if self.width is not None and self.height is not None and self.height > 0:
            return self.width / self.height
        return None

    @property
    def combined_score(self) -> float | None:
        """Calculate average of all available scores.

        Returns:
            Average score (0-1), or None if no scores available.
        """
        scores = [
            s
            for s in [self.text_density_score, self.line_regularity_score, self.document_likelihood_score]
            if s is not None
        ]
        if scores:
            return sum(scores) / len(scores)
        return None


class ReferenceExtraction(BaseModel):
    """Final structured extraction unit.

    Represents a single reference extracted from X content. This is the
    primary output of the pipeline.

    Attributes:
        source_tweet_id: Tweet where reference was found
        conversation_id: Thread identifier
        reference_type: Type of reference (book, article, etc.)
        title_candidate: Extracted or inferred title
        author_candidate: Extracted or inferred author
        source_candidate: Publication source or venue
        extracted_urls: URLs associated with reference
        ocr_text: Text extracted from images via OCR
        combined_text: Full text used for extraction
        confidence_tier: High/medium/low confidence
        confidence_score: Numerical confidence (0-1)
        evidence_signals: Factors supporting extraction
        short_note: Human-readable summary
    """

    source_tweet_id: str = Field(..., description="Source tweet identifier")
    conversation_id: str = Field(..., description="Thread identifier")
    reference_type: ReferenceType = Field(..., description="Type of reference")
    title_candidate: str | None = Field(default=None, description="Extracted title")
    author_candidate: str | None = Field(default=None, description="Extracted author")
    source_candidate: str | None = Field(default=None, description="Publication source")
    extracted_urls: list[str] = Field(default_factory=list, description="Associated URLs")
    ocr_text: str | None = Field(default=None, description="OCR-extracted text")
    combined_text: str | None = Field(default=None, description="Combined source text")
    confidence_tier: ConfidenceTier = Field(..., description="Confidence level")
    confidence_score: float = Field(..., ge=0, le=1, description="Confidence score (0-1)")
    evidence_signals: list[str] = Field(default_factory=list, description="Supporting factors")
    short_note: str | None = Field(default=None, description="Human-readable summary")

    @field_validator("title_candidate", "author_candidate", "source_candidate", "short_note")
    @classmethod
    def strip_text_fields(cls, v: str | None) -> str | None:
        """Remove surrounding whitespace from text fields."""
        if v is not None:
            return v.strip()
        return v

    def format_citation(self) -> str:
        """Format a simple citation from extracted fields.

        Returns:
            Formatted citation string.
        """
        parts = []
        if self.author_candidate:
            parts.append(self.author_candidate)
        if self.title_candidate:
            parts.append(f'"{self.title_candidate}"')
        if self.source_candidate:
            parts.append(self.source_candidate)

        if parts:
            return ", ".join(parts)
        return f"[Unknown reference from tweet {self.source_tweet_id}]"


class RunMetrics(BaseModel):
    """Metrics emitted per pipeline run.

    Tracks operational statistics for monitoring and cost control.
    All counters are non-negative.

    Attributes:
        tweets_fetched: Total tweets retrieved from API
        conversations_seen: Unique conversation IDs encountered
        conversations_expanded: Threads expanded beyond root tweet
        quoted_tweets_expanded: Quoted tweets fetched separately
        candidate_targets: Items passing initial gating
        media_items_seen: Media attachments processed
        media_items_flagged_for_ocr: Media sent to OCR
        references_extracted: Final reference records produced
        llm_fallback_count: LLM calls made for extraction
    """

    tweets_fetched: int = Field(default=0, ge=0, description="Total tweets fetched")
    conversations_seen: int = Field(default=0, ge=0, description="Unique conversations")
    conversations_expanded: int = Field(default=0, ge=0, description="Threads expanded")
    quoted_tweets_expanded: int = Field(default=0, ge=0, description="Quoted tweets fetched")
    candidate_targets: int = Field(default=0, ge=0, description="Items passing gating")
    media_items_seen: int = Field(default=0, ge=0, description="Media attachments processed")
    media_items_flagged_for_ocr: int = Field(
        default=0, ge=0, description="Media sent to OCR"
    )
    references_extracted: int = Field(default=0, ge=0, description="Final references produced")
    llm_fallback_count: int = Field(default=0, ge=0, description="LLM calls made")

    def increment(self, field: str, amount: int = 1) -> "RunMetrics":
        """Increment a counter field by amount.

        Args:
            field: Name of field to increment
            amount: Amount to add (default 1)

        Returns:
            Self for method chaining.

        Raises:
            AttributeError: If field doesn't exist.
            ValueError: If amount is negative.
        """
        if amount < 0:
            raise ValueError(f"Cannot increment by negative amount: {amount}")
        if not hasattr(self, field):
            raise AttributeError(f"RunMetrics has no field '{field}'")
        current = getattr(self, field)
        setattr(self, field, current + amount)
        return self

    def total_api_calls_estimate(self) -> int:
        """Estimate total API calls made during run.

        This is a rough estimate for cost monitoring.

        Returns:
            Estimated API call count.
        """
        # Tweets fetched + quoted expansions are separate API calls
        # OCR calls are separate
        # LLM calls are separate
        return (
            self.tweets_fetched
            + self.quoted_tweets_expanded
            + self.media_items_flagged_for_ocr
            + self.llm_fallback_count
        )
