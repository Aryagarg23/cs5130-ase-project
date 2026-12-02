"""Prepare captured source text for classification without changing stored bytes."""
from __future__ import annotations

import re


def prepare_source(text: str, metadata: dict) -> tuple[str, str | None]:
    """Abstain on failed captures, not on legitimate short posts or media warnings."""
    quality = metadata.get("source_quality") or {}
    warnings = " ".join(str(w) for w in quality.get("warnings", [])).casefold()
    extra = (metadata.get("tmep_metadata") or {}).get("extra") or {}
    if metadata.get("source_status") in {"failed", "preserved"} or not text.strip():
        return "", "No captured article text"
    if re.match(r"\s*(?:<!doctype\s+html|<html\b|<script\b)", text, re.I):
        return "", "Raw page markup or scripts instead of source text"
    if (str(extra.get("og:title", "")).strip() == "404"
            or re.search(r"/errors?/404(?:[/?#]|$)", str(extra.get("og:url", "")))):
        return "", "Captured an error page"
    if "chrome/nav share dominates body" in warnings:
        return "", "Navigation dominates the captured body"
    if "challenge suspected" in warnings and (len(text.strip()) < 800 or "empty markdown body" in warnings):
        return "", "Blocked or empty capture"
    if len(text.strip()) < 800 and re.search(
        r"please enable (?:javascript|js)|verify (?:that )?you are human|checking your browser|access denied", text, re.I
    ):
        return "", "Access challenge instead of source content"
    # Remove repeated paragraph/chrome blocks before sampling. Do not mistake
    # short social posts or partial image/heading fidelity for unusable content.
    seen, paragraphs = set(), []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        key = " ".join(paragraph.split()).casefold()
        if key in {"log in", "sign up", "post", "note", "$", "$?", "/$"} or key in seen:
            continue
        if key in {"related articles", "recommended stories", "you may also like", "how to listen"} and sum(map(len, paragraphs)) > 500:
            break
        seen.add(key)
        paragraphs.append(paragraph.strip())
    return "\n\n".join(paragraphs), None
