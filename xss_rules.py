"""Layer-1 Regex signature checks for obvious Cross-Site Scripting (XSS) patterns."""

from __future__ import annotations

import re

XSS_SIGNATURE_PATTERNS: tuple[str, ...] = (
    r"<script>.*?</script>",
    r"javascript:",
    r"onload\s*=",
    r"onerror\s*=",
    r"<svg",
    r"<img\s+src=.+onerror",
    r"alert\(",
    r"confirm\(",
    r"prompt\(",
)


def check_signatures(text: str) -> tuple[bool, str | None]:
    """Return (matched, pattern) if text hits a known static XSS signature."""
    if not text:
        return False, None
    for pattern in XSS_SIGNATURE_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE | re.DOTALL):
            return True, pattern
    return False, None
