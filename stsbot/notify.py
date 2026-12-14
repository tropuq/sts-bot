"""Telegram messages through a bot (the evaluation reports, stsbot.train.rounds).

The bot's token and the chat id stay out of git: the environment variables TELEGRAM_BOT_TOKEN and
TELEGRAM_CHAT_ID, or else data/telegram.json ({"token": "...", "chat_id": "..."}; data/ is not in git).
Neither is ever printed: errors name the problem, not the URL that holds the token.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SETTINGS = Path(__file__).resolve().parents[1] / "data" / "telegram.json"


def telegram_settings() -> tuple[str, str] | None:
    """(token, chat_id), or None when neither the environment nor data/telegram.json gives both."""
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not (token and chat):
        try:
            d = json.loads(SETTINGS.read_text(encoding="utf-8"))
            token, chat = d.get("token"), d.get("chat_id")
        except (OSError, ValueError):
            return None
    return (str(token).strip(), str(chat).strip()) if token and chat else None


def send_telegram(text: str, html: bool = False, retries: int = 3, timeout: float = 20.0) -> None:
    """Send one message (Telegram's limit is 4096 characters). Raises RuntimeError without the token
    in its text when there are no settings or every try failed."""
    settings = telegram_settings()
    if settings is None:
        raise RuntimeError(f"no Telegram settings: set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID or write {SETTINGS}")
    token, chat = settings
    fields = {"chat_id": chat, "text": text[:4096], "disable_web_page_preview": "true"}
    if html:
        fields["parse_mode"] = "HTML"
    data = urllib.parse.urlencode(fields).encode()
    error = "?"
    for attempt in range(retries):
        req = urllib.request.Request(f"https://api.telegram.org/bot{token}/sendMessage", data=data)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = json.loads(r.read().decode("utf-8"))
            if body.get("ok"):
                return
            error = f"Telegram said: {body.get('description')}"
        except urllib.error.HTTPError as e:
            try:
                error = f"HTTP {e.code}: {json.loads(e.read().decode('utf-8')).get('description')}"
            except (OSError, ValueError):
                error = f"HTTP {e.code}"
            if e.code < 500 and e.code != 429:  # our fault (bad token, chat or text): no retry
                break
        except (urllib.error.URLError, OSError, ValueError) as e:
            error = type(e).__name__ + (f": {e.reason}" if isinstance(e, urllib.error.URLError) else "")
        if attempt + 1 < retries:
            time.sleep(5 * 2 ** attempt)
    raise RuntimeError(f"Telegram message not sent: {error.replace(token, '<token>')}")
