"""X API v2 client for fetching user data and tweets.

This module provides a minimal, inspectable HTTP client for the X API.
It focuses on fetching latest tweets for a given handle with explicit
error handling and no hidden magic.
"""

from __future__ import annotations

from typing import Any

import httpx

from app.config import Settings


class XAPIError(Exception):
    """Base exception for X API errors."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class XClient:
    """Minimal X API v2 client.

    This client handles user lookup and tweet fetching with explicit
    field selection to minimize API usage and cost.

    Attributes:
        settings: Application settings containing bearer token and config
        client: httpx client instance
    """

    def __init__(self, settings: Settings) -> None:
        """Initialize the X API client.

        Args:
            settings: Application settings with x_api_bearer_token

        Raises:
            XAPIError: If bearer token is missing
        """
        self.settings = settings

        if not settings.x_api_bearer_token:
            raise XAPIError(
                "X_API_BEARER_TOKEN is required. "
                "Set it in your .env file or environment."
            )

        self.client = httpx.Client(
            base_url=settings.x_api_base_url,
            headers={
                "Authorization": f"Bearer {settings.x_api_bearer_token}",
                "Content-Type": "application/json",
            },
            timeout=settings.http_timeout_seconds,
        )

    def _make_request(self, method: str, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Make an HTTP request to the X API.

        Args:
            method: HTTP method (GET, POST, etc.)
            endpoint: API endpoint path
            params: Optional query parameters

        Returns:
            Parsed JSON response

        Raises:
            XAPIError: On HTTP errors or invalid responses
        """
        try:
            response = self.client.request(method, endpoint, params=params)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            status_code = e.response.status_code
            if status_code == 401:
                raise XAPIError("Authentication failed. Check your bearer token.", status_code)
            elif status_code == 404:
                raise XAPIError(f"Resource not found: {endpoint}", status_code)
            elif status_code == 429:
                raise XAPIError("Rate limit exceeded. Please wait before retrying.", status_code)
            else:
                raise XAPIError(f"HTTP {status_code}: {e.response.text}", status_code)
        except httpx.RequestError as e:
            raise XAPIError(f"Request failed: {e}")
        except json.JSONDecodeError as e:
            raise XAPIError(f"Invalid JSON response: {e}")

    def get_user_by_handle(self, handle: str) -> dict[str, Any]:
        """Look up a user by their X handle (username).

        Args:
            handle: X username without @ (e.g., "elonmusk")

        Returns:
            User object from X API

        Raises:
            XAPIError: If user not found or API error occurs
        """
        # Remove @ if present
        clean_handle = handle.lstrip("@")

        endpoint = f"/users/by/username/{clean_handle}"
        params = {
            "user.fields": "id,name,username,public_metrics",
        }

        response = self._make_request("GET", endpoint, params)

        if "data" not in response:
            raise XAPIError(f"User not found: @{clean_handle}")

        return response["data"]

    def get_latest_tweets(
        self,
        user_id: str,
        limit: int,
    ) -> dict[str, Any]:
        """Fetch latest tweets for a user.

        Requests minimal fields needed to populate RawTweet:
        - id, text, created_at, conversation_id, lang
        - author_id (for verification)
        - public_metrics (likes, reposts, replies, quotes)
        - entities (for URLs)
        - referenced_tweets (for replies and quotes)
        - attachments (for media keys)

        Args:
            user_id: X user ID (not handle)
            limit: Maximum tweets to fetch (capped by settings.max_latest_tweets)

        Returns:
            X API response containing tweets and includes/expansions

        Raises:
            XAPIError: On API errors
        """
        # Respect hard cap from settings
        max_limit = self.settings.max_latest_tweets
        actual_limit = min(limit, max_limit)

        endpoint = f"/users/{user_id}/tweets"
        params: dict[str, Any] = {
            # Tweet fields we need for RawTweet
            "tweet.fields": ",".join([
                "id",
                "text",
                "created_at",
                "conversation_id",
                "lang",
                "author_id",
                "public_metrics",
                "entities",
                "referenced_tweets",
                "attachments",
            ]),
            # Expansions for media and referenced tweets
            "expansions": ",".join([
                "attachments.media_keys",
                "referenced_tweets.id",
            ]),
            # Media fields for attachments
            "media.fields": ",".join([
                "media_key",
                "type",
                "url",
                "width",
                "height",
            ]),
            # Fetch limit (max 100 per request for user tweets)
            "max_results": min(actual_limit, 100),
        }

        response = self._make_request("GET", endpoint, params)

        if "data" not in response:
            # Empty response is valid - return as-is
            response["data"] = []

        return response

    def get_tweet_by_id(self, tweet_id: str) -> dict[str, Any]:
        """Fetch a single tweet by its ID.

        Used for expanding quoted tweets. Requests minimal fields
        needed for QuotedTweetRef construction.

        Args:
            tweet_id: The tweet ID to fetch

        Returns:
            Tweet object from X API

        Raises:
            XAPIError: If tweet not found or API error occurs
        """
        endpoint = f"/tweets/{tweet_id}"
        params = {
            # Minimal fields needed for QuotedTweetRef
            "tweet.fields": ",".join([
                "id",
                "text",
                "author_id",
                "attachments",
                "entities",
            ]),
            # Media expansion for attachment info
            "expansions": "attachments.media_keys",
            "media.fields": ",".join([
                "media_key",
                "type",
            ]),
        }

        response = self._make_request("GET", endpoint, params)

        if "data" not in response:
            raise XAPIError(f"Tweet not found: {tweet_id}", 404)

        return response["data"]

    def close(self) -> None:
        """Close the HTTP client."""
        self.client.close()

    def __enter__(self) -> "XClient":
        """Context manager entry."""
        return self

    def __exit__(self, *args: object) -> None:
        """Context manager exit."""
        self.close()


import json  # noqa: E402 - imported at end for _make_request usage
