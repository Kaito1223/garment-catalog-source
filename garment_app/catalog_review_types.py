"""Value contracts for local catalog correction and crop export."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Literal

SHA256: Final = re.compile(r"[0-9a-f]{64}")
TOKEN: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
PROPOSAL_NAME_LIMIT: Final = 120
Box = tuple[int, int, int, int]
Size = tuple[int, int]
Status = Literal["pending", "approved", "rejected"]


class ReviewError(ValueError):
    """Invalid input or review state."""


class AuthorizationError(ReviewError):
    """The operation requires an authenticated moderator."""


class RevisionConflict(ReviewError):
    """The review changed since the caller read it."""


class ExportError(ReviewError):
    """A versioned export could not be created."""


@dataclass(frozen=True, slots=True)
class ModeratorPrincipal:
    """Construct only from authenticated server identity and role, never request JSON."""

    subject: str
    is_moderator: bool


@dataclass(frozen=True, slots=True)
class SourceImage:
    raw_sha256: str
    rgb_sha256: str
    size: Size


@dataclass(frozen=True, slots=True)
class Submission:
    source: SourceImage
    box: Box
    crop_png: bytes
    catalog_id: str
    explanation: str
    consent: bool


@dataclass(frozen=True, slots=True)
class ProposalSubmission:
    source: SourceImage
    box: Box
    crop_png: bytes
    proposed_name: str
    explanation: str
    consent: bool


@dataclass(frozen=True, slots=True)
class Receipt:
    case_id: int
    suggestion_id: int
    revision: int
    duplicate: bool


@dataclass(frozen=True, slots=True)
class Decision:
    target: Receipt
    action: Literal["approve", "reject"]
    explanation: str


@dataclass(frozen=True, slots=True)
class CropIdentity:
    source: SourceImage
    box: Box
    crop_sha256: str


@dataclass(frozen=True, slots=True)
class Suggestion:
    id: int
    catalog_id: str | None
    identity: CropIdentity
    explanation: str
    status: Status
    proposed_name: str | None = None


@dataclass(frozen=True, slots=True)
class ReviewEvent:
    revision: int
    action: str
    suggestion_id: int | None
    related_case_id: int | None
    actor: str | None
    explanation: str
    at_utc: str


@dataclass(frozen=True, slots=True)
class ReviewCase:
    id: int
    revision: int
    merged_into: int | None
    suggestions: tuple[Suggestion, ...]
    history: tuple[ReviewEvent, ...]


@dataclass(frozen=True, slots=True)
class LabelCount:
    catalog_id: str | None
    pending_sources: int
    approved_sources: int
    conflicted_sources: int
    submitted: int
    approved: int
    exact_sources: int
    proposed_name: str | None = None


@dataclass(frozen=True, slots=True)
class ExportRequest:
    version: str
    manifest_sha256: str


@dataclass(frozen=True, slots=True)
class Provenance:
    """Trusted attestation for the exact source, native box and stored crop bytes."""

    identity: CropIdentity
    manifest_sha256: str
    source_group: str
    split: Literal["train", "validation", "test"]
    training_allowed: bool


# Verify current canonical source identity, crop pixels and holdout isolation against
# the pinned manifest. Return None if any is unknown. Never consume client attestations.
ProvenanceVerifier = Callable[[ExportRequest, CropIdentity, bytes], Provenance | None]


@dataclass(frozen=True, slots=True)
class ExportCrop:
    case_id: int
    revision: int
    suggestion_id: int
    catalog_id: str
    provenance: Provenance
    crop_png: bytes


@dataclass(frozen=True, slots=True)
class CropExport:
    request: ExportRequest
    rows: tuple[ExportCrop, ...]
    schema_version: Literal["catalog_garment_crop_review_v1"] = "catalog_garment_crop_review_v1"


def explanation_text(value: str) -> str:
    if not isinstance(value, str) or len(value) > 2000 or not value.strip():
        raise ReviewError("Explanation must contain 1–2000 characters")
    if any(not (char.isprintable() or char in "\r\n\t") for char in value):
        raise ReviewError("Explanation contains unsupported characters")
    return value.strip()


def moderator(principal: ModeratorPrincipal | None) -> str:
    if (not isinstance(principal, ModeratorPrincipal) or principal.is_moderator is not True
            or not isinstance(principal.subject, str) or not TOKEN.fullmatch(principal.subject)):
        raise AuthorizationError("Authenticated moderator required")
    return principal.subject
