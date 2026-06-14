"""Social media token manager with retry logic.

Manages authentication tokens for social media platform APIs. When a token
expires, attempts refresh up to 3 times at 10-second intervals. Logs an alert
if all refresh attempts fail.

Requirements traced: 2.5
"""

import asyncio
import logging
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

# Token refresh retry configuration
MAX_REFRESH_ATTEMPTS = 3
REFRESH_RETRY_INTERVAL_SECONDS = 10


class TokenRefreshError(Exception):
    """Raised when all token refresh attempts have failed."""

    def __init__(self, platform: str, attempts: int):
        self.platform = platform
        self.attempts = attempts
        super().__init__(
            f"Token refresh failed for platform '{platform}' "
            f"after {attempts} attempts"
        )


class TokenManager:
    """Manages authentication tokens for social media platform APIs.

    Tracks token expiry per platform and provides retry-based token refresh.
    When a token expires, the manager attempts to refresh it up to 3 times
    at 10-second intervals. If all attempts fail, an alert is logged.

    The actual token refresh logic is delegated to platform-specific refresh
    callables that must be registered before use.

    Attributes:
        _tokens: Dict mapping platform names to current access tokens.
        _expiry: Dict mapping platform names to token expiry datetimes.
        _refresh_callables: Dict mapping platform names to async refresh functions.

    Example:
        manager = TokenManager()

        # Register a platform's refresh function
        async def refresh_twitter_token() -> str:
            # Call Twitter's OAuth2 token refresh endpoint
            return "new_access_token"

        manager.register_refresh_callable("twitter", refresh_twitter_token)

        # Set initial token
        manager.set_token("twitter", "initial_token", expiry=some_datetime)

        # When token expires, refresh it
        new_token = await manager.refresh_token("twitter")
    """

    def __init__(self) -> None:
        """Initialize the token manager with empty state."""
        self._tokens: dict[str, str] = {}
        self._expiry: dict[str, datetime] = {}
        self._refresh_callables: dict[str, object] = {}

    def register_refresh_callable(
        self,
        platform: str,
        refresh_fn: object,
    ) -> None:
        """Register an async callable that performs token refresh for a platform.

        The callable should accept no arguments and return a new access token
        string, or raise an exception on failure.

        Args:
            platform: The platform identifier (e.g., 'twitter', 'reddit').
            refresh_fn: An async callable that returns a new token string.
        """
        self._refresh_callables[platform] = refresh_fn
        logger.info("Registered token refresh callable for platform=%s", platform)

    def set_token(
        self,
        platform: str,
        token: str,
        expiry: datetime | None = None,
    ) -> None:
        """Set or update the access token for a platform.

        Args:
            platform: The platform identifier.
            token: The access token string.
            expiry: Optional UTC datetime when the token expires.
                    If naive (no tzinfo), UTC is assumed.
        """
        self._tokens[platform] = token
        if expiry is not None:
            if expiry.tzinfo is None:
                expiry = expiry.replace(tzinfo=timezone.utc)
            self._expiry[platform] = expiry
        logger.debug("Token set for platform=%s, expiry=%s", platform, expiry)

    def get_token(self, platform: str) -> str | None:
        """Get the current access token for a platform.

        Args:
            platform: The platform identifier.

        Returns:
            The current token string, or None if no token is set.
        """
        return self._tokens.get(platform)

    def is_token_expired(self, platform: str) -> bool:
        """Check if a platform's token has expired.

        A token is considered expired if its recorded expiry time is
        at or before the current UTC time.

        Args:
            platform: The platform identifier.

        Returns:
            True if the token is expired or no expiry is recorded,
            False if the token is still valid.
        """
        expiry = self._expiry.get(platform)
        if expiry is None:
            # No expiry tracked; treat as potentially expired
            return True
        now = datetime.now(timezone.utc)
        return now >= expiry

    def get_token_expiry(self, platform: str) -> datetime | None:
        """Get the expiry datetime for a platform's token.

        Args:
            platform: The platform identifier.

        Returns:
            The UTC expiry datetime, or None if not tracked.
        """
        return self._expiry.get(platform)

    async def refresh_token(self, platform: str) -> str | None:
        """Attempt to refresh the authentication token for a platform.

        Retries up to 3 times at 10-second intervals. If all attempts fail,
        logs an alert and returns None.

        Args:
            platform: The platform identifier.

        Returns:
            The new access token string if refresh succeeds, or None if
            all refresh attempts fail.
        """
        refresh_fn = self._refresh_callables.get(platform)
        if refresh_fn is None:
            logger.error(
                "No refresh callable registered for platform=%s",
                platform,
            )
            return None

        for attempt in range(1, MAX_REFRESH_ATTEMPTS + 1):
            try:
                logger.info(
                    "Token refresh attempt %d/%d for platform=%s",
                    attempt,
                    MAX_REFRESH_ATTEMPTS,
                    platform,
                )
                new_token = await refresh_fn()

                if new_token and isinstance(new_token, str):
                    self._tokens[platform] = new_token
                    logger.info(
                        "Token refresh succeeded for platform=%s on attempt %d",
                        platform,
                        attempt,
                    )
                    return new_token
                else:
                    logger.warning(
                        "Token refresh returned invalid token for platform=%s, "
                        "attempt %d/%d",
                        platform,
                        attempt,
                        MAX_REFRESH_ATTEMPTS,
                    )

            except Exception as e:
                logger.warning(
                    "Token refresh attempt %d/%d failed for platform=%s: %s",
                    attempt,
                    MAX_REFRESH_ATTEMPTS,
                    platform,
                    str(e),
                )

            # Wait before retrying (except after the last attempt)
            if attempt < MAX_REFRESH_ATTEMPTS:
                await asyncio.sleep(REFRESH_RETRY_INTERVAL_SECONDS)

        # All attempts exhausted - log alert
        logger.critical(
            "ALERT: All %d token refresh attempts failed for platform=%s. "
            "Social media collection may be interrupted.",
            MAX_REFRESH_ATTEMPTS,
            platform,
        )

        return None

    def remove_token(self, platform: str) -> None:
        """Remove all token state for a platform.

        Args:
            platform: The platform identifier.
        """
        self._tokens.pop(platform, None)
        self._expiry.pop(platform, None)
        logger.info("Removed token state for platform=%s", platform)
