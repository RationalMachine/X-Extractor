"""Thread grouping and bounded expansion.

This module groups normalized tweets by conversation, performs bounded
expansion to find missing tweets in the same conversation, and expands
quoted tweets to provide context for reference extraction.

All functions are pure where possible for testability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.config import Settings
from app.models import ExpandedThread, QuotedTweetRef, RawTweet
from app.normalize import normalize_tweet
from app.x_client import XAPIError, XClient


@dataclass
class ExpansionResult:
    """Result of thread expansion for one conversation.

    Attributes:
        thread: The expanded thread with all tweets
        expansion_depth: Number of additional tweets added beyond initial set
        reason_flags: List of reasons for expansion
        quoted_tweets_attempted: Number of quoted tweets we tried to fetch
        quoted_tweets_expanded: Number of quoted tweets successfully fetched
        failed_quoted_ids: List of quoted tweet IDs that failed to fetch
    """

    thread: ExpandedThread
    expansion_depth: int
    reason_flags: list[str]
    quoted_tweets_attempted: int = 0
    quoted_tweets_expanded: int = 0
    failed_quoted_ids: list[str] = field(default_factory=list)


def group_tweets_by_conversation(tweets: list[RawTweet]) -> dict[str, list[RawTweet]]:
    """Group tweets by their conversation_id.

    Args:
        tweets: List of normalized RawTweet objects

    Returns:
        Dictionary mapping conversation_id to list of tweets in that conversation
    """
    groups: dict[str, list[RawTweet]] = {}

    for tweet in tweets:
        conv_id = tweet.conversation_id
        if conv_id not in groups:
            groups[conv_id] = []
        groups[conv_id].append(tweet)

    # Sort each group's tweets by created_at (chronological order)
    for conv_id in groups:
        groups[conv_id].sort(key=lambda t: t.created_at)

    return groups


def find_provisional_root(tweets: list[RawTweet]) -> RawTweet:
    """Find the provisional root tweet in a conversation group.

    The provisional root is the earliest tweet in the group by created_at.
    This is used when we don't have the true root (e.g., it wasn't in the
    initial fetch).

    Args:
        tweets: List of tweets in a conversation (must not be empty)

    Returns:
        The earliest tweet (provisional root)

    Raises:
        ValueError: If tweets list is empty
    """
    if not tweets:
        raise ValueError("Cannot find root of empty tweet list")

    return min(tweets, key=lambda t: t.created_at)


def merge_unique_tweets(
    existing: list[RawTweet],
    new_tweets: list[RawTweet],
) -> tuple[list[RawTweet], int]:
    """Merge new tweets into existing list, avoiding duplicates.

    Args:
        existing: Current list of tweets
        new_tweets: New tweets to add

    Returns:
        Tuple of (merged list, count of newly added tweets)
    """
    existing_ids = {t.tweet_id for t in existing}
    added_count = 0

    for tweet in new_tweets:
        if tweet.tweet_id not in existing_ids:
            existing.append(tweet)
            existing_ids.add(tweet.tweet_id)
            added_count += 1

    # Re-sort by created_at after merging
    existing.sort(key=lambda t: t.created_at)

    return existing, added_count


def build_quoted_tweet_ref(
    tweet_data: dict[str, Any],
    includes: dict[str, Any] | None = None,
) -> QuotedTweetRef:
    """Build a QuotedTweetRef from raw API tweet data.

    Args:
        tweet_data: Raw tweet object from X API
        includes: Optional includes object for media lookups

    Returns:
        Normalized QuotedTweetRef
    """
    tweet_id = str(tweet_data["id"])
    author_handle = tweet_data.get("author_id")  # Note: author_id is ID, not handle
    full_text = tweet_data.get("text")

    # Check for media
    has_media = False
    media_types: list[str] = []

    attachments = tweet_data.get("attachments", {})
    media_keys = attachments.get("media_keys", [])

    if media_keys:
        has_media = True
        if includes and "media" in includes:
            media_map = {
                m["media_key"]: m.get("type", "unknown")
                for m in includes["media"]
            }
            media_types = [media_map.get(k, "unknown") for k in media_keys]
        else:
            media_types = ["unknown"] * len(media_keys)

    # Extract URLs from entities
    urls: list[str] = []
    entities = tweet_data.get("entities", {})
    url_entities = entities.get("urls", [])
    for url_obj in url_entities:
        expanded = url_obj.get("expanded_url")
        if expanded:
            urls.append(expanded)

    return QuotedTweetRef(
        tweet_id=tweet_id,
        author_handle=author_handle,  # This will be user ID, not username
        full_text=full_text,
        has_media=has_media,
        media_types=media_types,
        urls=urls,
    )


def collect_quoted_tweet_ids(tweets: list[RawTweet]) -> list[str]:
    """Collect all unique quoted_tweet_id values from a list of tweets.

    Args:
        tweets: List of tweets to scan

    Returns:
        List of unique quoted tweet IDs
    """
    quoted_ids: set[str] = set()

    for tweet in tweets:
        if tweet.is_quote_tweet and tweet.quoted_tweet_id:
            quoted_ids.add(tweet.quoted_tweet_id)

    return sorted(quoted_ids)


class ThreadExpander:
    """Orchestrates bounded thread expansion and quoted tweet fetching.

    This class handles the expansion logic while respecting hard caps
    from settings. It is designed to be explicit and inspectable.
    """

    def __init__(self, client: XClient, settings: Settings) -> None:
        """Initialize the thread expander.

        Args:
            client: X API client instance
            settings: Application settings with hard caps
        """
        self.client = client
        self.settings = settings

    def expand_conversation(
        self,
        conversation_id: str,
        initial_tweets: list[RawTweet],
        author_handle: str,
        author_user_id: str,
    ) -> ExpansionResult:
        """Expand a single conversation with bounded same-author tweets.

        Strategy:
        1. Start with initial tweets grouped by conversation
        2. Fetch more recent tweets from the same author
        3. Filter locally by conversation_id to find related tweets
        4. Stop when no new tweets are found or depth cap is reached

        Args:
            conversation_id: The conversation ID to expand
            initial_tweets: Starting set of tweets for this conversation
            author_handle: Username of the target account
            author_user_id: User ID of the target account

        Returns:
            ExpansionResult with expanded thread and metadata
        """
        reason_flags = ["initial_fetch_group"]

        # Start with initial tweets
        all_tweets = list(initial_tweets)
        initial_count = len(all_tweets)

        # Bounded expansion loop
        expansion_depth = 0
        max_depth = self.settings.max_thread_depth

        while expansion_depth < max_depth:
            # Fetch additional tweets from the author
            # We fetch recent tweets and filter by conversation_id locally
            # This is the most practical approach with the X API v2
            try:
                # Fetch up to max_latest_tweets to have a pool to filter from
                # This respects the existing hard cap
                response = self.client.get_latest_tweets(
                    author_user_id,
                    limit=self.settings.max_latest_tweets,
                )

                # Filter to only tweets in this conversation
                conv_tweets_data = [
                    t for t in response.get("data", [])
                    if t.get("conversation_id") == conversation_id
                ]

                if not conv_tweets_data:
                    # No more tweets found in this conversation
                    break

                # Normalize and merge
                includes = response.get("includes", {})
                new_tweets = [
                    normalize_tweet(t, author_handle, includes)
                    for t in conv_tweets_data
                ]

                all_tweets, added_count = merge_unique_tweets(all_tweets, new_tweets)

                if added_count == 0:
                    # No new tweets added, we're done
                    break

                expansion_depth += 1
                if "added_same_conversation_tweets" not in reason_flags:
                    reason_flags.append("added_same_conversation_tweets")

            except XAPIError:
                # If expansion fails, return what we have
                break

        # Calculate actual depth (tweets added beyond initial)
        final_depth = len(all_tweets) - initial_count

        # Find root tweet ID
        sorted_tweets = sorted(all_tweets, key=lambda t: t.created_at)
        root_tweet_id = sorted_tweets[0].tweet_id

        # Build ExpandedThread (quoted tweets added later)
        thread = ExpandedThread(
            root_conversation_id=conversation_id,
            root_tweet_id=root_tweet_id,
            tweets=sorted_tweets,
            expansion_depth=final_depth,
            expansion_reason_flags=reason_flags,
        )

        return ExpansionResult(
            thread=thread,
            expansion_depth=final_depth,
            reason_flags=reason_flags,
        )

    def expand_quoted_tweets(
        self,
        tweets: list[RawTweet],
        max_quotes: int,
    ) -> tuple[list[QuotedTweetRef], list[str], int]:
        """Fetch and expand quoted tweets.

        Args:
            tweets: List of tweets to scan for quoted tweet references
            max_quotes: Maximum number of quoted tweets to fetch

        Returns:
            Tuple of (
                list of successfully expanded QuotedTweetRef,
                list of failed quoted tweet IDs,
                count of attempted fetches
            )
        """
        quoted_ids = collect_quoted_tweet_ids(tweets)

        # Respect the cap
        ids_to_fetch = quoted_ids[:max_quotes]
        attempted = len(ids_to_fetch)

        expanded: list[QuotedTweetRef] = []
        failed: list[str] = []

        for tweet_id in ids_to_fetch:
            try:
                tweet_data = self.client.get_tweet_by_id(tweet_id)
                # Note: We don't get includes for individual tweet fetches
                # The quoted tweet author handle won't be available in the
                # same way, but we still get useful text and metadata
                quoted_ref = build_quoted_tweet_ref(tweet_data, None)
                expanded.append(quoted_ref)
            except XAPIError:
                # Gracefully continue on failure
                failed.append(tweet_id)
                continue

        return expanded, failed, attempted

    def expand_threads(
        self,
        tweets: list[RawTweet],
        author_handle: str,
        author_user_id: str,
        expand_quotes: bool = True,
    ) -> list[ExpansionResult]:
        """Expand all threads from a list of tweets.

        This is the main orchestration method that:
        1. Groups tweets by conversation
        2. Expands each conversation with bounded same-author tweets
        3. Optionally expands quoted tweets

        Args:
            tweets: List of normalized tweets from initial fetch
            author_handle: Username of the target account
            author_user_id: User ID of the target account
            expand_quotes: Whether to fetch quoted tweet bodies

        Returns:
            List of ExpansionResult, one per conversation
        """
        # Group by conversation
        groups = group_tweets_by_conversation(tweets)

        results: list[ExpansionResult] = []
        quotes_remaining = self.settings.max_quoted_expansions_per_run

        for conversation_id, group_tweets in groups.items():
            # Expand this conversation
            result = self.expand_conversation(
                conversation_id=conversation_id,
                initial_tweets=group_tweets,
                author_handle=author_handle,
                author_user_id=author_user_id,
            )

            # Expand quoted tweets if enabled and within cap
            if expand_quotes and quotes_remaining > 0:
                max_for_this_thread = min(
                    quotes_remaining,
                    self.settings.max_quoted_expansions_per_run,
                )

                quoted_refs, failed_ids, attempted = self.expand_quoted_tweets(
                    result.thread.tweets,
                    max_quotes=max_for_this_thread,
                )

                # Update the thread with quoted tweets
                result.thread.quoted_tweets = quoted_refs
                result.quoted_tweets_attempted = attempted
                result.quoted_tweets_expanded = len(quoted_refs)
                result.failed_quoted_ids = failed_ids

                # Update reason flags
                if quoted_refs and "quoted_tweet_expanded" not in result.reason_flags:
                    result.reason_flags.append("quoted_tweet_expanded")

                # Decrement remaining quota
                quotes_remaining -= attempted

            results.append(result)

        return results
