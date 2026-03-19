"""CLI entrypoint for X Reference Extractor.

Provides commands for configuration inspection, fixture validation,
and fetching latest tweets from X.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import typer

from app.config import get_settings
from app.models import (
    CandidateDecision,
    ExpandedThread,
    RawTweet,
    ReferenceExtraction,
)

app = typer.Typer(
    name="x-ref",
    help="X Reference Extractor - Cost-disciplined reference extraction from X content",
    add_completion=False,
)


def _load_json_fixture(path: Path) -> dict[str, Any] | list[Any]:
    """Load and parse a JSON fixture file.

    Args:
        path: Path to JSON file

    Returns:
        Parsed JSON content

    Raises:
        json.JSONDecodeError: If file is not valid JSON
        FileNotFoundError: If file doesn't exist
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _validate_fixture(path: Path, model_class: type) -> tuple[bool, str]:
    """Validate a single fixture file against its model.

    Args:
        path: Path to fixture file
        model_class: Pydantic model class to validate against

    Returns:
        Tuple of (success, message)
    """
    try:
        data = _load_json_fixture(path)
        model_class.model_validate(data)
        return True, f"✓ {path.name}"
    except FileNotFoundError:
        return False, f"✗ {path.name} - file not found"
    except json.JSONDecodeError as e:
        return False, f"✗ {path.name} - invalid JSON: {e}"
    except Exception as e:
        return False, f"✗ {path.name} - validation error: {e}"


@app.command()
def show_settings() -> None:
    """Display current configuration (with secrets masked).

    Prints settings as JSON-like output suitable for debugging
    configuration issues without exposing API tokens.
    """
    settings = get_settings()
    masked = settings.masked_dict()

    typer.echo("Current Configuration:")
    typer.echo("-" * 40)
    for key, value in masked.items():
        # Format lists nicely
        if isinstance(value, list):
            if len(value) <= 3:
                display = str(value)
            else:
                display = f"[{len(value)} items: {', '.join(value[:3])}, ...]"
        else:
            display = repr(value)
        typer.echo(f"  {key}: {display}")


@app.command()
def validate_fixtures(
    fixtures_dir: Path = typer.Option(
        "tests/fixtures",
        help="Directory containing JSON fixture files",
    ),
) -> None:
    """Validate all JSON fixtures against their corresponding models.

    Loads each fixture file and validates it against the appropriate
    Pydantic model. Prints a concise success/failure report.

    Exit codes:
        0: All fixtures valid
        1: One or more fixtures invalid
    """
    # Map fixture filenames to their model classes
    fixture_mapping: dict[str, type] = {
        "raw_tweet_sample.json": RawTweet,
        "normalized_tweet_sample.json": RawTweet,
        "expanded_thread_sample.json": ExpandedThread,
        "candidate_decision_sample.json": CandidateDecision,
        "reference_extraction_sample.json": ReferenceExtraction,
    }

    typer.echo(f"Validating fixtures in: {fixtures_dir}")
    typer.echo("-" * 40)

    if not fixtures_dir.exists():
        typer.echo(f"Error: Fixtures directory not found: {fixtures_dir}", err=True)
        raise typer.Exit(code=1)

    results: list[tuple[bool, str]] = []

    for filename, model_class in fixture_mapping.items():
        fixture_path = fixtures_dir / filename
        success, message = _validate_fixture(fixture_path, model_class)
        results.append((success, message))
        typer.echo(f"  {message}")

    # Summary
    typer.echo("-" * 40)
    passed = sum(1 for success, _ in results if success)
    total = len(results)

    if passed == total:
        typer.echo(f"✓ All {total} fixtures validated successfully")
        raise typer.Exit(code=0)
    else:
        typer.echo(f"✗ {total - passed} of {total} fixtures failed validation", err=True)
        raise typer.Exit(code=1)


@app.command()
def fetch_latest(
    handle: str = typer.Argument(..., help="X handle/username (with or without @)"),
    limit: int = typer.Option(
        None,
        help="Maximum tweets to fetch (capped by max_latest_tweets setting)",
    ),
    output_dir: Path = typer.Option(
        "output",
        help="Base directory for output files",
    ),
    save_raw: bool = typer.Option(
        True,
        help="Save raw API responses alongside normalized data",
    ),
) -> None:
    """Fetch latest tweets for an X handle and normalize them.

    This command:
    1. Resolves the handle to a user ID
    2. Fetches the latest tweets (up to limit/max_latest_tweets)
    3. Normalizes them into RawTweet models
    4. Saves both raw and normalized data to output/<handle>/<timestamp>/

    Requires X_API_BEARER_TOKEN to be set in environment or .env file.
    """
    from app.x_client import XAPIError, XClient
    from app.normalize import normalize_tweets_response

    settings = get_settings()

    # Validate bearer token presence
    if not settings.x_api_bearer_token:
        typer.echo("Error: X_API_BEARER_TOKEN is not set.", err=True)
        typer.echo("Set it in your .env file or environment:", err=True)
        typer.echo("  export X_API_BEARER_TOKEN='your_token_here'", err=True)
        raise typer.Exit(code=1)

    # Determine actual limit
    if limit is None:
        limit = settings.max_latest_tweets
    actual_limit = min(limit, settings.max_latest_tweets)

    # Clean handle (remove @ if present)
    clean_handle = handle.lstrip("@")

    try:
        with XClient(settings) as client:
            # Fetch user
            typer.echo(f"Looking up user: @{clean_handle}...")
            try:
                user_data = client.get_user_by_handle(clean_handle)
            except XAPIError as e:
                if e.status_code == 404:
                    typer.echo(f"Error: User @{clean_handle} not found.", err=True)
                else:
                    typer.echo(f"Error: {e}", err=True)
                raise typer.Exit(code=1)

            user_id = user_data["id"]
            typer.echo(f"  Resolved to user ID: {user_id}")

            # Fetch tweets
            typer.echo(f"Fetching up to {actual_limit} latest tweets...")
            tweets_response = client.get_latest_tweets(user_id, actual_limit)

            raw_tweets_data = tweets_response.get("data", [])
            typer.echo(f"  Received {len(raw_tweets_data)} tweets")

            if not raw_tweets_data:
                typer.echo("No tweets found for this user.")
                raise typer.Exit(code=0)

            # Normalize tweets
            typer.echo("Normalizing tweets...")
            normalized_tweets = normalize_tweets_response(tweets_response, clean_handle)
            typer.echo(f"  Normalized {len(normalized_tweets)} tweets")

    except XAPIError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(code=1)
    except Exception as e:
        typer.echo(f"Unexpected error: {e}", err=True)
        raise typer.Exit(code=1)

    # Prepare output directory
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_output_dir = output_dir / clean_handle / timestamp
    run_output_dir.mkdir(parents=True, exist_ok=True)

    # Save outputs
    typer.echo(f"Saving outputs to: {run_output_dir}")

    # Raw user data
    user_file = run_output_dir / "raw_user.json"
    with open(user_file, "w", encoding="utf-8") as f:
        json.dump(user_data, f, indent=2, default=str)
    typer.echo(f"  ✓ {user_file.name}")

    if save_raw:
        # Raw tweets response
        raw_tweets_file = run_output_dir / "raw_tweets.json"
        with open(raw_tweets_file, "w", encoding="utf-8") as f:
            json.dump(tweets_response, f, indent=2, default=str)
        typer.echo(f"  ✓ {raw_tweets_file.name}")

    # Normalized tweets
    normalized_file = run_output_dir / "normalized_tweets.json"
    normalized_data = [t.model_dump(mode="json") for t in normalized_tweets]
    with open(normalized_file, "w", encoding="utf-8") as f:
        json.dump(normalized_data, f, indent=2, default=str)
    typer.echo(f"  ✓ {normalized_file.name}")

    # Run metadata
    metadata_file = run_output_dir / "run_metadata.json"
    metadata = {
        "handle": clean_handle,
        "user_id": user_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "raw_tweet_count": len(raw_tweets_data),
        "normalized_tweet_count": len(normalized_tweets),
        "requested_limit": limit,
        "actual_limit": actual_limit,
        "output_directory": str(run_output_dir),
    }
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)
    typer.echo(f"  ✓ {metadata_file.name}")

    # Print summary
    typer.echo("")
    typer.echo("Summary:")
    typer.echo(f"  Handle: @{clean_handle}")
    typer.echo(f"  User ID: {user_id}")
    typer.echo(f"  Raw tweets: {len(raw_tweets_data)}")
    typer.echo(f"  Normalized tweets: {len(normalized_tweets)}")
    typer.echo(f"  Output path: {run_output_dir}")


@app.command()
def expand_threads(
    handle: str = typer.Argument(..., help="X handle/username (with or without @)"),
    limit: int = typer.Option(
        None,
        help="Maximum tweets to fetch (capped by max_latest_tweets setting)",
    ),
    output_dir: Path = typer.Option(
        "output",
        help="Base directory for output files",
    ),
    expand_quotes: bool = typer.Option(
        True,
        help="Fetch quoted tweet bodies for context",
    ),
) -> None:
    """Fetch tweets and expand threads with bounded conversation expansion.

    This command:
    1. Fetches latest tweets for the handle
    2. Groups tweets by conversation_id
    3. Expands each conversation with same-author tweets (bounded by max_thread_depth)
    4. Optionally expands quoted tweets (bounded by max_quoted_expansions_per_run)
    5. Saves expanded threads to output/<handle>/<timestamp>/

    Requires X_API_BEARER_TOKEN to be set in environment or .env file.
    """
    from app.normalize import normalize_tweets_response
    from app.thread_expander import ThreadExpander
    from app.x_client import XAPIError, XClient

    settings = get_settings()

    # Validate bearer token presence
    if not settings.x_api_bearer_token:
        typer.echo("Error: X_API_BEARER_TOKEN is not set.", err=True)
        typer.echo("Set it in your .env file or environment:", err=True)
        typer.echo("  export X_API_BEARER_TOKEN='your_token_here'", err=True)
        raise typer.Exit(code=1)

    # Determine actual limit
    if limit is None:
        limit = settings.max_latest_tweets
    actual_limit = min(limit, settings.max_latest_tweets)

    # Clean handle (remove @ if present)
    clean_handle = handle.lstrip("@")

    try:
        with XClient(settings) as client:
            # Fetch user
            typer.echo(f"Looking up user: @{clean_handle}...")
            try:
                user_data = client.get_user_by_handle(clean_handle)
            except XAPIError as e:
                if e.status_code == 404:
                    typer.echo(f"Error: User @{clean_handle} not found.", err=True)
                else:
                    typer.echo(f"Error: {e}", err=True)
                raise typer.Exit(code=1)

            user_id = user_data["id"]
            typer.echo(f"  Resolved to user ID: {user_id}")

            # Fetch tweets
            typer.echo(f"Fetching up to {actual_limit} latest tweets...")
            tweets_response = client.get_latest_tweets(user_id, actual_limit)

            raw_tweets_data = tweets_response.get("data", [])
            typer.echo(f"  Received {len(raw_tweets_data)} tweets")

            if not raw_tweets_data:
                typer.echo("No tweets found for this user.")
                raise typer.Exit(code=0)

            # Normalize tweets
            typer.echo("Normalizing tweets...")
            normalized_tweets = normalize_tweets_response(tweets_response, clean_handle)
            typer.echo(f"  Normalized {len(normalized_tweets)} tweets")

            # Expand threads
            typer.echo("Expanding threads...")
            expander = ThreadExpander(client, settings)
            expansion_results = expander.expand_threads(
                tweets=normalized_tweets,
                author_handle=clean_handle,
                author_user_id=user_id,
                expand_quotes=expand_quotes,
            )
            typer.echo(f"  Expanded {len(expansion_results)} conversation(s)")

            # Count stats
            total_quoted_attempted = sum(r.quoted_tweets_attempted for r in expansion_results)
            total_quoted_expanded = sum(r.quoted_tweets_expanded for r in expansion_results)

    except XAPIError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(code=1)
    except Exception as e:
        typer.echo(f"Unexpected error: {e}", err=True)
        raise typer.Exit(code=1)

    # Prepare output directory
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_output_dir = output_dir / clean_handle / timestamp
    run_output_dir.mkdir(parents=True, exist_ok=True)

    # Save outputs
    typer.echo(f"Saving outputs to: {run_output_dir}")

    # Normalized tweets
    normalized_file = run_output_dir / "normalized_tweets.json"
    normalized_data = [t.model_dump(mode="json") for t in normalized_tweets]
    with open(normalized_file, "w", encoding="utf-8") as f:
        json.dump(normalized_data, f, indent=2, default=str)
    typer.echo(f"  ✓ {normalized_file.name}")

    # Expanded threads
    threads_file = run_output_dir / "expanded_threads.json"
    threads_data = []
    for result in expansion_results:
        thread_dict = result.thread.model_dump(mode="json")
        thread_dict["_expansion_meta"] = {
            "expansion_depth": result.expansion_depth,
            "reason_flags": result.reason_flags,
            "quoted_tweets_attempted": result.quoted_tweets_attempted,
            "quoted_tweets_expanded": result.quoted_tweets_expanded,
            "failed_quoted_ids": result.failed_quoted_ids,
        }
        threads_data.append(thread_dict)
    with open(threads_file, "w", encoding="utf-8") as f:
        json.dump(threads_data, f, indent=2, default=str)
    typer.echo(f"  ✓ {threads_file.name}")

    # Run metadata
    metadata_file = run_output_dir / "run_metadata.json"
    metadata = {
        "handle": clean_handle,
        "user_id": user_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "initial_tweet_count": len(normalized_tweets),
        "conversation_groups": len(expansion_results),
        "expanded_threads": len(expansion_results),
        "quoted_tweets_attempted": total_quoted_attempted,
        "quoted_tweets_expanded": total_quoted_expanded,
        "output_directory": str(run_output_dir),
        "settings_used": {
            "max_thread_depth": settings.max_thread_depth,
            "max_quoted_expansions_per_run": settings.max_quoted_expansions_per_run,
            "expand_quotes_enabled": expand_quotes,
        },
    }
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)
    typer.echo(f"  ✓ {metadata_file.name}")

    # Print summary
    typer.echo("")
    typer.echo("Summary:")
    typer.echo(f"  Handle: @{clean_handle}")
    typer.echo(f"  User ID: {user_id}")
    typer.echo(f"  Initial tweets: {len(normalized_tweets)}")
    typer.echo(f"  Conversation groups: {len(expansion_results)}")
    typer.echo(f"  Expanded threads: {len(expansion_results)}")
    if expand_quotes:
        typer.echo(f"  Quoted tweets: {total_quoted_expanded}/{total_quoted_attempted} expanded")
    typer.echo(f"  Output path: {run_output_dir}")


@app.command()
def filter_candidates(
    handle: str = typer.Argument(..., help="X handle/username (with or without @)"),
    limit: int = typer.Option(
        None,
        help="Maximum tweets to fetch (capped by max_latest_tweets setting)",
    ),
    output_dir: Path = typer.Option(
        "output",
        help="Base directory for output files",
    ),
    expand_quotes: bool = typer.Option(
        True,
        help="Fetch quoted tweet bodies for context",
    ),
) -> None:
    """Fetch, expand, filter, and gate candidates for processing.

    This command runs the full pipeline:
    1. Fetches latest tweets for the handle
    2. Normalizes and expands threads with bounded expansion
    3. Scores threads for candidacy (external URLs, media, cues)
    4. Creates and gates media candidates for OCR
    5. Saves decisions for inspection

    Requires X_API_BEARER_TOKEN to be set in environment or .env file.
    """
    from app.candidate_filter import filter_thread_candidates
    from app.media_gate import collect_media_candidates, count_ocr_candidates
    from app.normalize import normalize_tweets_response
    from app.thread_expander import ThreadExpander
    from app.x_client import XAPIError, XClient

    settings = get_settings()

    # Validate bearer token presence
    if not settings.x_api_bearer_token:
        typer.echo("Error: X_API_BEARER_TOKEN is not set.", err=True)
        typer.echo("Set it in your .env file or environment:", err=True)
        typer.echo("  export X_API_BEARER_TOKEN='your_token_here'", err=True)
        raise typer.Exit(code=1)

    # Determine actual limit
    if limit is None:
        limit = settings.max_latest_tweets
    actual_limit = min(limit, settings.max_latest_tweets)

    # Clean handle (remove @ if present)
    clean_handle = handle.lstrip("@")

    try:
        with XClient(settings) as client:
            # Fetch user
            typer.echo(f"Looking up user: @{clean_handle}...")
            try:
                user_data = client.get_user_by_handle(clean_handle)
            except XAPIError as e:
                if e.status_code == 404:
                    typer.echo(f"Error: User @{clean_handle} not found.", err=True)
                else:
                    typer.echo(f"Error: {e}", err=True)
                raise typer.Exit(code=1)

            user_id = user_data["id"]
            typer.echo(f"  Resolved to user ID: {user_id}")

            # Fetch tweets
            typer.echo(f"Fetching up to {actual_limit} latest tweets...")
            tweets_response = client.get_latest_tweets(user_id, actual_limit)

            raw_tweets_data = tweets_response.get("data", [])
            typer.echo(f"  Received {len(raw_tweets_data)} tweets")

            if not raw_tweets_data:
                typer.echo("No tweets found for this user.")
                raise typer.Exit(code=0)

            # Normalize tweets
            typer.echo("Normalizing tweets...")
            normalized_tweets = normalize_tweets_response(tweets_response, clean_handle)
            typer.echo(f"  Normalized {len(normalized_tweets)} tweets")

            # Expand threads
            typer.echo("Expanding threads...")
            expander = ThreadExpander(client, settings)
            expansion_results = expander.expand_threads(
                tweets=normalized_tweets,
                author_handle=clean_handle,
                author_user_id=user_id,
                expand_quotes=expand_quotes,
            )
            typer.echo(f"  Expanded {len(expansion_results)} conversation(s)")

            # Filter candidates
            typer.echo("Filtering thread candidates...")
            threads = [r.thread for r in expansion_results]
            thread_decisions = filter_thread_candidates(threads, settings)
            candidate_count = sum(1 for _, d in thread_decisions if d.is_candidate)
            typer.echo(f"  {candidate_count}/{len(thread_decisions)} threads are candidates")

            # Collect and gate media candidates
            typer.echo("Gating media for OCR...")
            media_candidates = collect_media_candidates(
                thread_decisions,
                max_candidates=settings.max_media_ocr_per_run,
            )
            ocr_count = count_ocr_candidates(media_candidates)
            typer.echo(f"  {ocr_count}/{len(media_candidates)} media items flagged for OCR")

    except XAPIError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(code=1)
    except Exception as e:
        typer.echo(f"Unexpected error: {e}", err=True)
        raise typer.Exit(code=1)

    # Prepare output directory
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_output_dir = output_dir / clean_handle / timestamp
    run_output_dir.mkdir(parents=True, exist_ok=True)

    # Save outputs
    typer.echo(f"Saving outputs to: {run_output_dir}")

    # Normalized tweets
    normalized_file = run_output_dir / "normalized_tweets.json"
    normalized_data = [t.model_dump(mode="json") for t in normalized_tweets]
    with open(normalized_file, "w", encoding="utf-8") as f:
        json.dump(normalized_data, f, indent=2, default=str)
    typer.echo(f"  ✓ {normalized_file.name}")

    # Expanded threads
    threads_file = run_output_dir / "expanded_threads.json"
    threads_data = []
    for result in expansion_results:
        thread_dict = result.thread.model_dump(mode="json")
        thread_dict["_expansion_meta"] = {
            "expansion_depth": result.expansion_depth,
            "reason_flags": result.reason_flags,
            "quoted_tweets_attempted": result.quoted_tweets_attempted,
            "quoted_tweets_expanded": result.quoted_tweets_expanded,
            "failed_quoted_ids": result.failed_quoted_ids,
        }
        threads_data.append(thread_dict)
    with open(threads_file, "w", encoding="utf-8") as f:
        json.dump(threads_data, f, indent=2, default=str)
    typer.echo(f"  ✓ {threads_file.name}")

    # Candidate decisions
    decisions_file = run_output_dir / "candidate_decisions.json"
    decisions_data = [
        {
            "thread_root_id": thread.root_tweet_id,
            "decision": decision.model_dump(mode="json"),
        }
        for thread, decision in thread_decisions
    ]
    with open(decisions_file, "w", encoding="utf-8") as f:
        json.dump(decisions_data, f, indent=2, default=str)
    typer.echo(f"  ✓ {decisions_file.name}")

    # Media candidates
    media_file = run_output_dir / "media_candidates.json"
    media_data = [c.model_dump(mode="json") for c in media_candidates]
    with open(media_file, "w", encoding="utf-8") as f:
        json.dump(media_data, f, indent=2, default=str)
    typer.echo(f"  ✓ {media_file.name}")

    # Run metadata
    metadata_file = run_output_dir / "run_metadata.json"
    metadata = {
        "handle": clean_handle,
        "user_id": user_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "normalized_tweet_count": len(normalized_tweets),
        "expanded_thread_count": len(expansion_results),
        "candidate_thread_count": candidate_count,
        "rejected_thread_count": len(thread_decisions) - candidate_count,
        "media_items_seen": len(media_candidates),
        "media_items_flagged_for_ocr": ocr_count,
        "output_directory": str(run_output_dir),
        "settings_used": {
            "max_thread_depth": settings.max_thread_depth,
            "max_quoted_expansions_per_run": settings.max_quoted_expansions_per_run,
            "max_media_ocr_per_run": settings.max_media_ocr_per_run,
            "expand_quotes_enabled": expand_quotes,
        },
    }
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)
    typer.echo(f"  ✓ {metadata_file.name}")

    # Print summary
    typer.echo("")
    typer.echo("Summary:")
    typer.echo(f"  Handle: @{clean_handle}")
    typer.echo(f"  User ID: {user_id}")
    typer.echo(f"  Normalized tweets: {len(normalized_tweets)}")
    typer.echo(f"  Expanded threads: {len(expansion_results)}")
    typer.echo(f"  Candidate threads: {candidate_count}")
    typer.echo(f"  Rejected threads: {len(thread_decisions) - candidate_count}")
    typer.echo(f"  Media items seen: {len(media_candidates)}")
    typer.echo(f"  Media flagged for OCR: {ocr_count}")
    typer.echo(f"  Output path: {run_output_dir}")


@app.command()
def extract(
    handle: str = typer.Argument(..., help="X handle/username (with or without @)"),
    limit: int = typer.Option(
        None,
        help="Maximum tweets to fetch (capped by max_latest_tweets setting)",
    ),
    output_dir: Path = typer.Option(
        "output",
        help="Base directory for output files",
    ),
    expand_quotes: bool = typer.Option(
        True,
        help="Fetch quoted tweet bodies for context",
    ),
    score_threshold: float | None = typer.Option(
        None,
        help="Minimum score for thread candidacy (defaults to config candidate_score_threshold)",
    ),
) -> None:
    """Run full pipeline: fetch, expand, filter, OCR, and extract references.

    This command runs the complete pipeline:
    1. Fetches latest tweets for the handle
    2. Normalizes and expands threads with bounded expansion
    3. Scores threads for candidacy
    4. Creates and gates media candidates for OCR
    5. Executes OCR for approved media
    6. Extracts references using rule-based patterns
    7. Saves structured ReferenceExtraction outputs

    Requires X_API_BEARER_TOKEN to be set in environment or .env file.
    """
    from app.candidate_filter import filter_thread_candidates
    from app.extraction import extract_references_for_thread, execute_ocr_for_candidates
    from app.media_gate import collect_media_candidates, count_ocr_candidates
    from app.models import RunMetrics
    from app.normalize import normalize_tweets_response
    from app.thread_expander import ThreadExpander
    from app.x_client import XAPIError, XClient

    settings = get_settings()

    # Validate bearer token presence
    if not settings.x_api_bearer_token:
        typer.echo("Error: X_API_BEARER_TOKEN is not set.", err=True)
        typer.echo("Set it in your .env file or environment:", err=True)
        typer.echo("  export X_API_BEARER_TOKEN='your_token_here'", err=True)
        raise typer.Exit(code=1)

    # Determine actual limit
    if limit is None:
        limit = settings.max_latest_tweets
    actual_limit = min(limit, settings.max_latest_tweets)

    # Clean handle (remove @ if present)
    clean_handle = handle.lstrip("@")

    # Initialize metrics
    metrics = RunMetrics()

    try:
        with XClient(settings) as client:
            # Fetch user
            typer.echo(f"Looking up user: @{clean_handle}...")
            try:
                user_data = client.get_user_by_handle(clean_handle)
            except XAPIError as e:
                if e.status_code == 404:
                    typer.echo(f"Error: User @{clean_handle} not found.", err=True)
                else:
                    typer.echo(f"Error: {e}", err=True)
                raise typer.Exit(code=1)

            user_id = user_data["id"]
            typer.echo(f"  Resolved to user ID: {user_id}")

            # Fetch tweets
            typer.echo(f"Fetching up to {actual_limit} latest tweets...")
            tweets_response = client.get_latest_tweets(user_id, actual_limit)

            raw_tweets_data = tweets_response.get("data", [])
            metrics.tweets_fetched = len(raw_tweets_data)
            typer.echo(f"  Received {len(raw_tweets_data)} tweets")

            if not raw_tweets_data:
                typer.echo("No tweets found for this user.")
                raise typer.Exit(code=0)

            # Normalize tweets
            typer.echo("Normalizing tweets...")
            normalized_tweets = normalize_tweets_response(tweets_response, clean_handle)
            typer.echo(f"  Normalized {len(normalized_tweets)} tweets")

            # Expand threads
            typer.echo("Expanding threads...")
            expander = ThreadExpander(client, settings)
            expansion_results = expander.expand_threads(
                tweets=normalized_tweets,
                author_handle=clean_handle,
                author_user_id=user_id,
                expand_quotes=expand_quotes,
            )
            metrics.conversations_expanded = len(expansion_results)
            typer.echo(f"  Expanded {len(expansion_results)} conversation(s)")

            # Count quoted expansions
            total_quoted_expanded = sum(r.quoted_tweets_expanded for r in expansion_results)
            metrics.quoted_tweets_expanded = total_quoted_expanded

            # Filter candidates
            typer.echo("Filtering thread candidates...")
            threads = [r.thread for r in expansion_results]
            # Use CLI override if provided, otherwise use config value
            actual_threshold = score_threshold if score_threshold is not None else settings.candidate_score_threshold
            thread_decisions = filter_thread_candidates(threads, settings, actual_threshold)
            candidate_count = sum(1 for _, d in thread_decisions if d.is_candidate)
            metrics.candidate_targets = candidate_count
            typer.echo(f"  {candidate_count}/{len(thread_decisions)} threads are candidates")

            # Collect and gate media candidates
            typer.echo("Gating media for OCR...")
            media_candidates = collect_media_candidates(
                thread_decisions,
                max_candidates=settings.max_media_ocr_per_run,
            )
            metrics.media_items_seen = len(media_candidates)
            ocr_count = count_ocr_candidates(media_candidates)
            typer.echo(f"  {ocr_count}/{len(media_candidates)} media items flagged for OCR")

            # Execute OCR
            typer.echo("Executing OCR for approved media...")
            ocr_results = execute_ocr_for_candidates(
                media_candidates,
                max_ocr=settings.max_media_ocr_per_run,
            )
            metrics.media_items_flagged_for_ocr = len(ocr_results)
            typer.echo(f"  OCR completed for {len(ocr_results)} media items")

            # Extract references from candidate threads
            typer.echo("Extracting references...")
            all_references: list[ReferenceExtraction] = []

            for thread, decision in thread_decisions:
                if not decision.is_candidate:
                    continue

                thread_refs = extract_references_for_thread(
                    thread,
                    media_candidates,
                    max_ocr_per_thread=5,  # Cap per thread
                )
                all_references.extend(thread_refs)

            metrics.references_extracted = len(all_references)
            typer.echo(f"  Extracted {len(all_references)} reference(s)")

    except XAPIError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(code=1)
    except Exception as e:
        typer.echo(f"Unexpected error: {e}", err=True)
        raise typer.Exit(code=1)

    # Prepare output directory
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_output_dir = output_dir / clean_handle / timestamp
    run_output_dir.mkdir(parents=True, exist_ok=True)

    # Save outputs
    typer.echo(f"Saving outputs to: {run_output_dir}")

    # Normalized tweets
    normalized_file = run_output_dir / "normalized_tweets.json"
    normalized_data = [t.model_dump(mode="json") for t in normalized_tweets]
    with open(normalized_file, "w", encoding="utf-8") as f:
        json.dump(normalized_data, f, indent=2, default=str)
    typer.echo(f"  ✓ {normalized_file.name}")

    # Expanded threads
    threads_file = run_output_dir / "expanded_threads.json"
    threads_data = []
    for result in expansion_results:
        thread_dict = result.thread.model_dump(mode="json")
        thread_dict["_expansion_meta"] = {
            "expansion_depth": result.expansion_depth,
            "reason_flags": result.reason_flags,
            "quoted_tweets_attempted": result.quoted_tweets_attempted,
            "quoted_tweets_expanded": result.quoted_tweets_expanded,
            "failed_quoted_ids": result.failed_quoted_ids,
        }
        threads_data.append(thread_dict)
    with open(threads_file, "w", encoding="utf-8") as f:
        json.dump(threads_data, f, indent=2, default=str)
    typer.echo(f"  ✓ {threads_file.name}")

    # Candidate decisions
    decisions_file = run_output_dir / "candidate_decisions.json"
    decisions_data = [
        {
            "thread_root_id": thread.root_tweet_id,
            "decision": decision.model_dump(mode="json"),
        }
        for thread, decision in thread_decisions
    ]
    with open(decisions_file, "w", encoding="utf-8") as f:
        json.dump(decisions_data, f, indent=2, default=str)
    typer.echo(f"  ✓ {decisions_file.name}")

    # Media candidates
    media_file = run_output_dir / "media_candidates.json"
    media_data = [c.model_dump(mode="json") for c in media_candidates]
    with open(media_file, "w", encoding="utf-8") as f:
        json.dump(media_data, f, indent=2, default=str)
    typer.echo(f"  ✓ {media_file.name}")

    # OCR results
    ocr_file = run_output_dir / "ocr_results.json"
    with open(ocr_file, "w", encoding="utf-8") as f:
        json.dump(ocr_results, f, indent=2, default=str)
    typer.echo(f"  ✓ {ocr_file.name}")

    # Reference extractions
    references_file = run_output_dir / "reference_extractions.json"
    references_data = [r.model_dump(mode="json") for r in all_references]
    with open(references_file, "w", encoding="utf-8") as f:
        json.dump(references_data, f, indent=2, default=str)
    typer.echo(f"  ✓ {references_file.name}")

    # Run metadata
    metadata_file = run_output_dir / "run_metadata.json"
    metadata = {
        "handle": clean_handle,
        "user_id": user_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "normalized_tweet_count": len(normalized_tweets),
        "expanded_thread_count": len(expansion_results),
        "candidate_thread_count": candidate_count,
        "rejected_thread_count": len(thread_decisions) - candidate_count,
        "media_items_seen": len(media_candidates),
        "media_items_flagged_for_ocr": ocr_count,
        "ocr_items_processed": len(ocr_results),
        "references_extracted": len(all_references),
        "output_directory": str(run_output_dir),
        "metrics": metrics.model_dump(mode="json"),
        "settings_used": {
            "max_thread_depth": settings.max_thread_depth,
            "max_quoted_expansions_per_run": settings.max_quoted_expansions_per_run,
            "max_media_ocr_per_run": settings.max_media_ocr_per_run,
            "expand_quotes_enabled": expand_quotes,
            "score_threshold": actual_threshold,
        },
    }
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)
    typer.echo(f"  ✓ {metadata_file.name}")

    # Print summary
    typer.echo("")
    typer.echo("Summary:")
    typer.echo(f"  Handle: @{clean_handle}")
    typer.echo(f"  User ID: {user_id}")
    typer.echo(f"  Normalized tweets: {len(normalized_tweets)}")
    typer.echo(f"  Expanded threads: {len(expansion_results)}")
    typer.echo(f"  Candidate threads: {candidate_count}")
    typer.echo(f"  Media items seen: {len(media_candidates)}")
    typer.echo(f"  Media flagged for OCR: {ocr_count}")
    typer.echo(f"  OCR items processed: {len(ocr_results)}")
    typer.echo(f"  References extracted: {len(all_references)}")
    typer.echo(f"  Output path: {run_output_dir}")


@app.command()
def version() -> None:
    """Show version information."""
    from app import __version__

    typer.echo(f"X Reference Extractor v{__version__}")


# For direct script execution
if __name__ == "__main__":
    app()
