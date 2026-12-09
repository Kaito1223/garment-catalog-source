"""Server-side OIDC authorization for garment catalog review."""

from collections.abc import Mapping, Sequence
from datetime import date, time
from hashlib import sha256
from typing import Literal
from urllib.parse import urlsplit

from garment_app.catalog_review_types import ModeratorPrincipal

type _Value = str | bool | int | float | date | time | Sequence[_Value] | Mapping[str, _Value] | None
type ReviewSecrets = Literal["catalog_review", "catalog_review_hosted"]


def _valid_oidc_issuer(issuer: str) -> bool:
    if not issuer.isascii() or any(char.isspace() for char in issuer):
        return False
    if not issuer.isprintable() or any(char in issuer for char in "?#\\*"):
        return False
    try:
        url = urlsplit(issuer)
        port = url.port
    except ValueError:
        return False
    return (
        url.scheme == "https"
        and bool(url.hostname)
        and url.username is None
        and (port is None or port > 0)
    )


def _matches_allowlist(claims: Mapping[str, object], allowlist: _Value) -> bool:
    """Authorize trusted OIDC claims against a complete, valid server allowlist."""
    if claims.get("is_logged_in") is not True or not isinstance(allowlist, list):
        return False
    issuer, subject = claims.get("iss"), claims.get("sub")
    if not isinstance(issuer, str) or not isinstance(subject, str):
        return False

    matched = False
    for entry in allowlist:
        if not isinstance(entry, Mapping) or entry.keys() != {"iss", "sub"}:
            return False
        allowed_issuer, allowed_subject = entry["iss"], entry["sub"]
        if not isinstance(allowed_issuer, str) or not _valid_oidc_issuer(allowed_issuer):
            return False
        if not (
            isinstance(allowed_subject, str)
            and 0 < len(allowed_subject) <= 255
            and allowed_subject.isascii()
            and allowed_subject.isprintable()
            and allowed_subject.strip() == allowed_subject
        ):
            return False
        matched |= issuer == allowed_issuer and subject == allowed_subject
    return matched


def is_catalog_moderator(claims: Mapping[str, object], allowlist: _Value) -> bool:
    return _matches_allowlist(claims, allowlist)


def current_user_can_moderate() -> bool:
    """Read Streamlit's authenticated identity and server-only moderator settings."""
    return current_moderator() is not None


def current_moderator(section: ReviewSecrets = "catalog_review") -> ModeratorPrincipal | None:
    claims = _authorized_claims(section, "moderators")
    if claims is None:
        return None
    issuer, subject = claims
    identity = f"{issuer}\0{subject}".encode("ascii")
    return ModeratorPrincipal(f"oidc-{sha256(identity).hexdigest()}", True)


def current_user_can_submit_hosted() -> bool:
    return _authorized_claims("catalog_review_hosted", "invitees") is not None


def _authorized_claims(section: ReviewSecrets, key: Literal["moderators", "invitees"]) -> tuple[str, str] | None:
    import streamlit as st

    try:
        config: _Value = st.secrets.get(section)
        if not isinstance(config, Mapping):
            return None
        if section == "catalog_review_hosted" and config.get("enabled") is not True:
            return None
        claims = {key: st.user.get(key) for key in ("is_logged_in", "iss", "sub")}
        issuer, subject = claims["iss"], claims["sub"]
        if isinstance(issuer, str) and isinstance(subject, str) and _matches_allowlist(claims, config.get(key)):
            return issuer, subject
    except (OSError, UnicodeError):
        # Streamlit reports missing and unparseable secrets as FileNotFoundError.
        return None
    return None
