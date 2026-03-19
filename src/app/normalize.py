"""Normalization layer for X API responses.

Transforms raw X API tweet objects into typed RawTweet models.
All functions are pure and easily testable.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.models import RawTweet


def parse_created_at(timestamp_str: str) -> datetime:
    """Parse X API timestamp string to datetime.

    X API returns ISO 8601 format: "2024-03-15T14:30:00.000Z"

    Args:
        timestamp_str: ISO 8601 timestamp from X API

    Returns:
        UTC datetime object
    """
    # Handle both with and without milliseconds
    if "." in timestamp_str:
        # Remove the Z and parse with microseconds
        clean = timestamp_str.rstrip("Z")
        # Truncate to microseconds if needed (max 6 digits)
        if len(clean.split(".")[1]) > 6:
            base, frac = clean.split(".")
            clean = f"{base}.{frac[:6]}"
        return datetime.fromisoformat(clean).replace(tzinfo=timezone.utc)
    else:
        # No milliseconds
        return datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))


def extract_urls_from_entities(entities: dict[str, Any] | None) -> list[str]:
    """Extract URLs from tweet entities.

    Args:
        entities: The entities object from X API tweet

    Returns:
        List of expanded URLs
    """
    if not entities:
        return []

    urls: list[str] = []
    url_entities = entities.get("urls", [])

    for url_obj in url_entities:
        # Prefer expanded_url for the final destination
        expanded = url_obj.get("expanded_url")
        if expanded:
            urls.append(expanded)
        else:
            # Fallback to display_url or url
            display = url_obj.get("display_url")
            if display:
                urls.append(f"https://{display}")

    return urls


def extract_media_info(
    tweet: dict[str, Any],
    includes: dict[str, Any] | None,
) -> tuple[bool, list[str], list[str], list[str | None]]:
    """Extract media information from tweet and includes.

    Args:
        tweet: Raw tweet object from X API
        includes: Includes object from X API response containing media

    Returns:
        Tuple of (has_media, media_keys, media_types, media_urls)
    """
    attachments = tweet.get("attachments", {})
    media_keys = attachments.get("media_keys", [])

    if not media_keys:
        return False, [], [], []

    # Build media key -> info mapping from includes
    media_types: list[str] = []
    media_urls: list[str | None] = []
    
    if includes and "media" in includes:
        media_map = {
            m["media_key"]: {
                "type": m.get("type", "unknown"),
                "url": m.get("url"),  # Photo URLs
                "preview_image_url": m.get("preview_image_url"),  # Video thumbnails
            }
            for m in includes["media"]
        }
        for key in media_keys:
            info = media_map.get(key, {"type": "unknown", "url": None})
            media_types.append(info["type"])
            # Prefer url for photos, fallback to preview_image_url for videos
            media_urls.append(info["url"] or info.get("preview_image_url"))
    else:
        # No includes available, use placeholders
        media_types = ["unknown"] * len(media_keys)
        media_urls = [None] * len(media_keys)

    return True, media_keys, media_types, media_urls


def extract_referenced_tweet_info(
    tweet: dict[str, Any],
) -> tuple[bool, str | None, bool, str | None, str | None]:
    """Extract referenced tweet information (replies and quotes).

    Args:
        tweet: Raw tweet object from X API

    Returns:
        Tuple of (
            is_reply,
            in_reply_to_tweet_id,
            is_quote_tweet,
            quoted_tweet_id,
            in_reply_to_user_handle
        )
        Note: in_reply_to_user_handle is typically not available from
        the tweet object itself and will be None.
    """
    referenced = tweet.get("referenced_tweets", [])

    is_reply = False
    in_reply_to_tweet_id: str | None = None
    is_quote_tweet = False
    quoted_tweet_id: str | None = None

    for ref in referenced:
        ref_type = ref.get("type", "")
        ref_id = ref.get("id", "")

        if ref_type == "replied_to":
            is_reply = True
            in_reply_to_tweet_id = ref_id
        elif ref_type == "quoted":
            is_quote_tweet = True
            quoted_tweet_id = ref_id

    # in_reply_to_user_handle is not directly available from tweet object
    # Would require fetching the parent tweet or using expansions
    in_reply_to_user_handle: str | None = None

    return (
        is_reply,
        in_reply_to_tweet_id,
        is_quote_tweet,
        quoted_tweet_id,
        in_reply_to_user_handle,
    )


def extract_public_metrics(tweet: dict[str, Any]) -> dict[str, int]:
    """Extract public metrics from tweet.

    Args:
        tweet: Raw tweet object from X API

    Returns:
        Dict with like_count, repost_count, reply_count, quote_count
        Missing metrics default to 0
    """
    metrics = tweet.get("public_metrics", {})

    return {
        "like_count": metrics.get("like_count", 0),
        "repost_count": metrics.get("retweet_count", 0) or metrics.get("repost_count", 0),
        "reply_count": metrics.get("reply_count", 0),
        "quote_count": metrics.get("quote_count", 0),
    }


def normalize_tweet(
    tweet: dict[str, Any],
    author_handle: str,
    includes: dict[str, Any] | None = None,
) -> RawTweet:
    """Normalize a raw X API tweet into a RawTweet model.

    This is the primary normalization function that transforms X API
    response data into our canonical RawTweet representation.

    Args:
        tweet: Raw tweet object from X API
        author_handle: The username of the tweet author
        includes: Optional includes object from X API (for media lookups)

    Returns:
        Normalized RawTweet model
    """
    # Extract basic fields
    tweet_id = str(tweet["id"])
    conversation_id = str(tweet.get("conversation_id", tweet_id))
    full_text = tweet.get("text", "")
    lang = tweet.get("lang")
    created_at_str = tweet.get("created_at", "")

    # Parse timestamp
    if created_at_str:
        created_at = parse_created_at(created_at_str)
    else:
        # Fallback to current time if missing (shouldn't happen)
        created_at = datetime.now(timezone.utc)

    # Extract media info
    has_media, media_keys, media_types, media_urls = extract_media_info(tweet, includes)

    # Extract URLs from entities
    entities = tweet.get("entities", {})
    urls = extract_urls_from_entities(entities)

    # Extract referenced tweet info (replies, quotes)
    (
        is_reply,
        in_reply_to_tweet_id,
        is_quote_tweet,
        quoted_tweet_id,
        in_reply_to_user_handle,
    ) = extract_referenced_tweet_info(tweet)

    # Extract metrics
    metrics = extract_public_metrics(tweet)

    # Build RawTweet with raw source preserved
    return RawTweet(
        tweet_id=tweet_id,
        conversation_id=conversation_id,
        author_handle=author_handle,
        created_at=created_at,
        full_text=full_text,
        lang=lang,
        is_reply=is_reply,
        in_reply_to_tweet_id=in_reply_to_tweet_id,
        in_reply_to_user_handle=in_reply_to_user_handle,
        is_quote_tweet=is_quote_tweet,
        quoted_tweet_id=quoted_tweet_id,
        has_media=has_media,
        media_keys=media_keys,
        media_types=media_types,
        media_urls=media_urls,
        urls=urls,
        like_count=metrics["like_count"],
        repost_count=metrics["repost_count"],
        reply_count=metrics["reply_count"],
        quote_count=metrics["quote_count"],
        raw_source=tweet,  # Preserve original for debugging
    )


def normalize_tweets_response(
    response: dict[str, Any],
    author_handle: str,
) -> list[RawTweet]:
    """Normalize an X API tweets response into a list of RawTweets.

    Args:
        response: Full X API response from user tweets endpoint
        author_handle: The username of the tweet author

    Returns:
        List of normalized RawTweet models
    """
    tweets_data = response.get("data", [])
    includes = response.get("includes", {})

    normalized: list[RawTweet] = []
    for tweet in tweets_data:
        try:
            raw_tweet = normalize_tweet(tweet, author_handle, includes)
            normalized.append(raw_tweet)
        except Exception as e:
            # Log warning but continue processing other tweets
            # In production, you'd want proper logging here
            print(f"Warning: Failed to normalize tweet {tweet.get('id')}: {e}")
            continue

    return normalized
