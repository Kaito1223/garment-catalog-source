import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import streamlit as st

from garment_app.catalog_patterns import CATALOG_PATTERNS
from garment_app.catalog_review import CatalogReview
from garment_app.catalog_review_auth import current_moderator, current_user_can_submit_hosted
from garment_app.catalog_review_types import AuthorizationError, ModeratorPrincipal, ProposalSubmission, Receipt, ReviewError, Submission

CATALOG: dict[str, str] = {pattern.id: pattern.label for pattern in CATALOG_PATTERNS}
STORAGE_ERROR = "The review store is unavailable. Retry or contact the operator."


@dataclass(frozen=True, slots=True)
class HostedReview:
    dsn: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class ReviewAccess:
    backend: Path | HostedReview

    @property
    def hosted(self) -> bool:
        return isinstance(self.backend, HostedReview)

    def require_moderator(self) -> ModeratorPrincipal:
        principal = current_moderator("catalog_review_hosted" if self.hosted else "catalog_review")
        if principal is None:
            raise AuthorizationError("Moderator access is required.")
        return principal

    def submit(self, claim: Submission | ProposalSubmission) -> Receipt:
        if self.hosted and not current_user_can_submit_hosted():
            raise AuthorizationError("An invited account is required to submit hosted feedback.")
        return self.open().submit(claim)

    def open(self) -> CatalogReview:
        if isinstance(self.backend, Path):
            return CatalogReview(self.backend, CATALOG)
        try:
            from garment_app.catalog_review_postgres import PostgresStore

            store = PostgresStore(self.backend.dsn, role="catalog_review_app", local_test=False)
        except (ImportError, OSError, ReviewError, ValueError):
            raise ReviewError(STORAGE_ERROR) from None
        return CatalogReview(store, CATALOG)


def configured_review() -> ReviewAccess | None:
    local = os.environ.get("GARMENT_CATALOG_REVIEW_DB")
    try:
        hosted = st.secrets.get("catalog_review_hosted")
    except (OSError, UnicodeError):
        hosted = None
    if hosted is not None and (not isinstance(hosted, Mapping) or hosted.get("enabled", False) is not False):
        if local or not isinstance(hosted, Mapping) or hosted.get("enabled") is not True:
            st.warning("Catalog review settings are invalid or conflicting. Contact the operator.")
            return None
        dsn = hosted.get("postgres_dsn")
        if not isinstance(dsn, str) or not dsn.strip() or "\0" in dsn:
            st.warning(STORAGE_ERROR)
            return None
        return ReviewAccess(HostedReview(dsn))
    if not local:
        return None
    path = Path(local)
    if (st.get_option("server.address") not in {"127.0.0.1", "::1", "localhost"}
            or not path.is_absolute() or path.drive.startswith("\\\\")):
        st.warning("Catalog review requires a loopback server and an absolute private local database path.")
        return None
    return ReviewAccess(path)
