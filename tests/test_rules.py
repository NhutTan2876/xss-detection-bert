"""Offline unit tests for Layer-1 static XSS signature detection."""

from __future__ import annotations

from xss_rules import check_signatures


def test_detects_obvious_script_and_event_handlers():
    samples = (
        "<script>alert(1)</script>",
        "<svg/onload=alert(1)>",
        "<img src=x onerror=confirm(1)>",
        "javascript:alert(1)",
        "prompt(1)",
    )
    for s in samples:
        matched, pattern = check_signatures(s)
        assert matched is True and pattern is not None, s


def test_case_insensitive_detection():
    matched, pattern = check_signatures("<ScRiPt>ALERT(1)</ScRiPt>")
    assert matched is True and pattern is not None

    matched_ev, _ = check_signatures("<IMG SRC=x OnErRoR=alert(1)>")
    assert matched_ev is True


def test_benign_text_passes():
    benign_samples = (
        "Hello world, thanks for the great product!",
        "Order #12345 shipped on 2026-12-20.",
        "Price is $100 and quantity is 2.",
        "Use HTML encoding to display text safely.",
    )
    for s in benign_samples:
        matched, pattern = check_signatures(s)
        assert matched is False and pattern is None, (s, pattern)


def test_empty_input():
    assert check_signatures("") == (False, None)
