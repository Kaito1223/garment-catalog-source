import sqlite3
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
from typing import Literal

import streamlit as st
from PIL import Image
from streamlit.errors import StreamlitAPIException

from garment_app.catalog_patterns import search_patterns
from garment_app.catalog_review import CatalogReview
from garment_app.catalog_review_auth import current_user_can_submit_hosted
from garment_app.catalog_review_types import (
    AuthorizationError, Decision, Receipt, ReviewCase, ReviewError,
    PROPOSAL_NAME_LIMIT, ProposalSubmission, RevisionConflict, SourceImage, Submission, Suggestion,
)
from garment_app.streamlit_preview import Inspection, native_box
from garment_app.streamlit_review_access import CATALOG, STORAGE_ERROR, ReviewAccess


def _clear_correction_fields() -> None:
    for field in ("label", "name", "reason", "consent"):
        st.session_state.pop(f"catalog_correction_{field}", None)


def show_correction(access: ReviewAccess, result: Inspection, selected: int) -> None:
    st.subheader("Suggest a pattern correction")
    if access.hosted:
        if not _review_sign_in("submit hosted catalog feedback"):
            return
        if not current_user_can_submit_hosted():
            st.error("This account is not invited to submit hosted feedback.")
            return
    if result.source_size != result.size or result.raw_sha256 is None:
        st.info("Submission unavailable: this selection cannot be verified in native upload pixels. "
                "Processed-photo boxes cannot be submitted.")
        return
    box = native_box(result.detections[selected])
    target = f"{result.raw_sha256}-{selected}-{box}"
    previous = st.session_state.get("catalog_correction_target")
    if previous != target:
        st.session_state["catalog_correction_target"] = target
        _clear_correction_fields()
        for field in ("search", "mode", "notice"):
            st.session_state.pop(f"catalog_correction_{field}", None)

    st.caption(f"Only box {selected + 1} is eligible. Fixed native XYXY: {', '.join(map(str, box))}.")
    notice: Receipt | None = st.session_state.pop("catalog_correction_notice", None)
    if notice is not None:
        _clear_correction_fields()
        _show_receipt(notice, proposal=True, hosted=access.hosted)
    mode = st.radio("Pattern correction type", ("Existing catalog pattern", "Pattern not listed", "Unsure"),
                    key="catalog_correction_mode", on_change=_clear_correction_fields)
    if mode == "Unsure":
        st.info("Unsure assigns no pattern label. Nothing is submitted.")
        return
    proposal = mode == "Pattern not listed"
    if proposal:
        st.caption("This is a non-training proposal for moderator review. It does not create a catalog class.")
        target_name = st.text_input("Proposed pattern name", max_chars=PROPOSAL_NAME_LIMIT,
                                    key="catalog_correction_name").strip()
    else:
        target_name = _catalog_selection()
    reason = st.text_area("Explain why this pattern fits the selected crop", max_chars=2000,
                          key="catalog_correction_reason").strip()
    field = "proposed name" if proposal else "catalog label"
    location = "in the private hosted review store" if access.hosted else "locally"
    st.caption(f"This crop, its exact identity and box, the {field}, and your explanation are kept {location} for "
               "moderator review. The full photo and filename are not saved. Do not include people or personal information.")
    consent = st.checkbox(f"I consent to saving this crop {location}",
                          key="catalog_correction_consent")
    action = "Submit proposal" if proposal else "Submit correction"
    ready = bool(target_name and reason and consent)
    if not st.button(action, type="primary", key=f"catalog-submit-{target}-{mode}", disabled=not ready) or not ready:
        return
    source = SourceImage(result.raw_sha256, sha256(str(result.size).encode() + result.pixels).hexdigest(), result.size)
    try:
        with Image.frombytes("RGB", result.size, result.pixels) as image, image.crop(box) as crop, BytesIO() as data:
            crop.save(data, format="PNG")
            kind = ProposalSubmission if proposal else Submission
            claim = kind(source, box, data.getvalue(), target_name, reason, consent)
        receipt = access.submit(claim)
    except ReviewError as error:
        st.error(str(error))
        return
    except (OSError, sqlite3.Error):
        st.error(STORAGE_ERROR)
        return
    if proposal:
        st.session_state["catalog_correction_notice"] = receipt
        st.rerun()
    _show_receipt(receipt, proposal=False, hosted=access.hosted)


def _catalog_selection() -> str:
    query = st.text_input("Search by label, alias or country", key="catalog_correction_search")
    matches = {pattern.id: pattern.label for pattern in search_patterns(query)}
    if st.session_state.get("catalog_correction_label") not in matches:
        st.session_state.pop("catalog_correction_label", None)
    label = st.selectbox("Catalog pattern", tuple(matches), index=None, format_func=matches.__getitem__,
                         key="catalog_correction_label", disabled=not matches)
    if not matches:
        st.info("No matching catalog pattern. Change the search or choose Pattern not listed.")
    return label or ""


def _show_receipt(receipt: Receipt, *, proposal: bool, hosted: bool) -> None:
    if hosted:
        st.success("Proposal received for moderator review, not for training." if proposal else "Correction received for review.")
        return
    reference = f"(case {receipt.case_id}, suggestion {receipt.suggestion_id})."
    if receipt.duplicate:
        st.info(f"Exact duplicate. No new suggestion was created {reference}")
    elif proposal:
        st.success(f"Proposal saved as pending for moderator review, not for training {reference}")
    else:
        st.success(f"Correction saved for review {reference}")


def _label(catalog_id: str | None, proposed_name: str | None) -> str:
    if catalog_id is None:
        return f"Proposal: {proposed_name}"
    return CATALOG.get(catalog_id, catalog_id)


def _close_case() -> None:
    st.session_state.pop("catalog_open_case", None)
    st.session_state.pop("catalog_decision_notice", None)


def _review_sign_in(purpose: str) -> bool:
    try:
        logged_in = st.user.get("is_logged_in") is True
    except (OSError, UnicodeError):
        logged_in = False
    if logged_in:
        if st.button("Sign out", key="catalog_logout"):
            _close_case()
            try:
                st.logout()
            except (StreamlitAPIException, OSError, UnicodeError, ValueError):
                st.error("Sign-out is unavailable. Contact the operator.")
            return False
        return True
    _close_case()
    st.info(f"Sign in with the operator's OpenID Connect provider to {purpose}.")
    if st.button("Sign in with OpenID Connect", type="primary", key="catalog_login"):
        try:
            st.login()
        except (StreamlitAPIException, OSError, UnicodeError, ValueError):
            st.error("Sign-in is unavailable. Ask the operator to check the OIDC configuration.")
    return False


def show_moderation(access: ReviewAccess) -> None:
    st.header("Moderate catalog corrections and proposals")
    if not _review_sign_in("access the review queue"):
        return

    try:
        principal = access.require_moderator()
        review = access.open()
        cases = review.list_cases(access.require_moderator())
        counts = review.counts(access.require_moderator())
        owner = (access.hosted, principal.subject)
        opened: tuple[tuple[bool, str], ReviewCase] | None = st.session_state.get("catalog_open_case")
        if opened is not None and opened[0] != owner:
            _close_case()
        elif opened is not None and opened[1].id not in cases:
            _close_case()
            st.warning("The open case is no longer in the queue. No decision was recorded. Select a current case.")
        st.caption("Submitted and approved count suggestion rows. Submitted includes rejected rows; approved means currently "
                   "approved. Exact sources deduplicate identical decoded RGB images per pattern or proposal name. "
                   "These are not independent source groups or export-eligible crop counts.")
        if counts:
            st.dataframe([{"Pattern or proposal": _label(row.catalog_id, row.proposed_name),
                           "Submitted": row.submitted, "Approved": row.approved, "Exact sources": row.exact_sources,
                           "Pending exact sources": row.pending_sources, "Approved exact sources": row.approved_sources,
                           "Conflicted exact sources": row.conflicted_sources} for row in counts],
                         hide_index=True, alt="Suggestion counts and exact decoded source counts by pattern or proposal")
        if not cases:
            st.info("No corrections or proposals have been submitted yet.")
            return
        case_id = st.selectbox("Review case", cases, index=None, format_func=lambda value: f"Case {value}",
                               key="catalog_case_id", on_change=_close_case)
        if st.button("Open current revision", disabled=case_id is None, key="catalog_open") and case_id is not None:
            st.session_state["catalog_open_case"] = (owner, review.get_case(access.require_moderator(), case_id))
        opened = st.session_state.get("catalog_open_case")
        if opened is not None and opened[0] == owner and opened[1].id == case_id:
            if st.button("Close case", key="catalog_close", on_click=_close_case):
                return
            _show_decision(access, review, opened[1])
    except AuthorizationError:
        _close_case()
        st.error("This account is not authorized to moderate catalog corrections.")
    except ReviewError as error:
        st.error(str(error))
    except (OSError, sqlite3.Error):
        st.error(STORAGE_ERROR)


def _show_decision(access: ReviewAccess, review: CatalogReview, case: ReviewCase) -> None:
    st.subheader(f"Case {case.id} · revision {case.revision}")
    notice = st.session_state.pop("catalog_decision_notice", None)
    if notice is not None:
        st.success(notice)
    if case.merged_into is not None:
        st.info(f"This case was merged into case {case.merged_into}. Open that case to review it.")
        return
    active = next((item for item in case.suggestions if item.status == "approved"), None)
    if len({(item.catalog_id, " ".join((item.proposed_name or "").casefold().split()))
            for item in case.suggestions if item.status != "rejected"}) > 1:
        st.warning("Competing suggestions share this region. Review them before deciding.")
    if active is not None:
        st.caption(f"Active approval: {_label(active.catalog_id, active.proposed_name)}. Reject it before approving a replacement.")
    key = f"catalog-decision-{case.id}-{case.revision}"
    by_id = {item.id: item for item in case.suggestions}
    options = {item.id: f"{_label(item.catalog_id, item.proposed_name)} · {item.status} · #{item.id}"
               for item in case.suggestions}
    selected = st.selectbox("Suggestion", tuple(by_id), key=f"{key}-suggestion", format_func=options.__getitem__)
    if selected is not None:
        _show_suggestion(access, review, case, by_id[selected])
    if case.history:
        with st.expander("Decision history"):
            st.dataframe([{"Revision": event.revision, "Action": event.action, "Suggestion": event.suggestion_id,
                           "Recorded at (UTC)": event.at_utc, "Explanation": event.explanation}
                          for event in case.history], hide_index=True, alt="Catalog case history by revision")


def _show_suggestion(access: ReviewAccess, review: CatalogReview, case: ReviewCase, item: Suggestion) -> None:
    crop = review.get_crop(access.require_moderator(), item.id)
    # Keep protected media off Streamlit's separate media-file URL.
    uri = f"data:image/png;base64,{b64encode(crop).decode('ascii')}"
    st.image(uri, alt="Submitted native crop of the selected garment", width="content")
    st.caption(f"Native XYXY: {', '.join(map(str, item.identity.box))}. Submitted explanation:")
    st.text(item.explanation)
    if item.proposed_name is not None:
        st.caption("Unlisted proposal. It cannot be approved, added to the catalog, or exported for training here.")
    key = f"catalog-decision-{case.id}-{case.revision}-{item.id}"
    if item.status == "rejected":
        return
    reason = st.text_area("Decision explanation", max_chars=2000, key=f"{key}-reason")
    can_approve = (item.status == "pending" and item.catalog_id in CATALOG
                   and not any(suggestion.status == "approved" for suggestion in case.suggestions))
    action: Literal["approve", "reject"] | None = None
    if item.proposed_name is None and st.button("Approve", type="primary", key=f"{key}-approve",
                                                disabled=not can_approve or not reason.strip()):
        action = "approve"
    if st.button("Reject proposal" if item.proposed_name is not None else "Reject",
                 key=f"{key}-reject", disabled=not reason.strip()):
        action = "reject"
    if action is None:
        return
    try:
        revision = review.decide(access.require_moderator(), Decision(Receipt(case.id, item.id, case.revision, False),
                                                               action, reason))
    except RevisionConflict:
        st.session_state.pop("catalog_open_case", None)
        st.warning("This case changed. No decision was recorded. Open the current revision and review it again.")
        return
    principal = access.require_moderator()
    updated = review.get_case(principal, case.id)
    st.session_state["catalog_open_case"] = ((access.hosted, principal.subject), updated)
    st.session_state[f"catalog-decision-{case.id}-{updated.revision}-suggestion"] = item.id
    st.session_state["catalog_decision_notice"] = f"Decision recorded at revision {revision}."
    st.rerun()
