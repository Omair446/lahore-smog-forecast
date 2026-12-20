"""Small HTTP helper: retries with backoff on rate limits / server errors, and never prints API keys."""
from __future__ import annotations

import logging
import time

import requests

log = logging.getLogger(__name__)
_session: requests.Session | None = None


class FetchError(RuntimeError):
    pass


def _get_session() -> requests.Session:
    global _session
    if _session is None:
        _session = requests.Session()
        _session.headers["User-Agent"] = "smogcast-lahore/1.0 (student air-quality project)"
    return _session


def _redact(text: str, secrets: list[str]) -> str:
    for s in secrets:
        if s:
            text = text.replace(s, "***")
    return text


def get(url: str, params: dict | None = None, headers: dict | None = None, *,
        as_text: bool = False, timeout: int = 90, retries: int = 5, backoff: float = 3.0,
        secrets: list[str] | None = None):
    """GET a URL and return JSON (or text). Retries 429 / 5xx / network errors."""
    secrets = secrets or []
    last_error = "unknown error"
    for attempt in range(retries):
        try:
            resp = _get_session().get(url, params=params, headers=headers, timeout=timeout)
        except requests.RequestException as e:
            last_error = f"network error: {type(e).__name__}"
            wait = backoff * (2 ** attempt)
            log.warning("%s - retrying in %.0fs", last_error, wait)
            time.sleep(wait)
            continue

        if resp.status_code == 429 and "daily" in resp.text.lower():
            # a daily quota will not reset in minutes - fail now instead of wasting the run
            raise FetchError(_redact(f"Daily request limit reached at {url.split('?')[0]}: {resp.text[:150]}", secrets))
        if resp.status_code == 429 or resp.status_code >= 500:
            retry_after = resp.headers.get("Retry-After", "")
            wait = float(retry_after) if retry_after.isdigit() else backoff * (2 ** attempt)
            last_error = f"HTTP {resp.status_code}"
            log.warning("%s from %s - retrying in %.0fs", last_error,
                        _redact(url, secrets).split("?")[0], wait)
            time.sleep(min(wait, 120))
            continue

        if resp.status_code >= 400:
            raise FetchError(_redact(f"HTTP {resp.status_code} for {url}: {resp.text[:300]}", secrets))

        return resp.text if as_text else resp.json()

    raise FetchError(_redact(f"Gave up on {url.split('?')[0]} after {retries} tries ({last_error})", secrets))
