# Garment Catalog Preview v1.4.0

Private deployment of the university coursework demo. Use Streamlit Community
Cloud with Python 3.12 and entry point `garment_app/streamlit_app.py`. Keep
the deployed app invite-only.

The app and serving models are for catalog garment and textile product photos
only. Predictions are provisional. Inspection is session-local and review is
off by default. In private hosted review, only signed-in review invitees can
submit a selected native crop with consent, and only separately authorized
moderators can access the review queue. Full uploads are not saved.

The [v1.4.0 corresponding-source ZIP](https://github.com/Kaito1223/garment-catalog-source/archive/refs/tags/v1.4.0.zip)
is offered separately from the private app. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).

Serving defaults use the sanitized detector and intact sealed six-label DINOv2
classifier, including Plain clothing. Unsure is an abstention, not a class.

Uploads up to 24 megapixels and 12,288 pixels per side are accepted within the 8 MiB file limit. Large photos are resized for analysis; their coordinates refer to the resized photo.

## Initial rollout: sign-in diagnostics only

This is a local release candidate. **Do not deploy until the matching v1.4.0
corresponding source is publicly available at the URL above and verified without
an account.** Keep the app and serving repository private, and leave the v1.3.0
source tag and both serving checkpoints unchanged.

Follow the [sign-in-only checklist](garment_app/README_catalog_review_auth.md#temporary-hosted-sign-in-self-check).
Leave hosted and local feedback disabled. Remove or disable the temporary setup
flag after the owner verifies their own identity. This returns the app to
ordinary catalog inspection without feedback.

See the [hosted review guide](garment_app/STREAMLIT.md#opt-in-private-hosted-catalog-review)
and [PostgreSQL operations and migrations](garment_app/README_catalog_review_postgres.md).
The runtime requirements include OIDC support and the PostgreSQL driver. The
hosting invite gate remains required independently of the feedback allowlists.
No live secrets or database are included. Keep hosted feedback disabled until
the operator completes the OIDC, database, consent and retention checks. The
offline SQLite export, intake and retention command guides describe separate
workflows; their command-line tools are not in this serving bundle.
