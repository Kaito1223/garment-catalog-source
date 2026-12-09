# Catalog review moderator gate

`catalog_review_auth.py` gates the optional Streamlit moderation view. Enable
review as described in [STREAMLIT.md](STREAMLIT.md#opt-in-local-catalog-review)
or configure a separate [private hosted instance](STREAMLIT.md#opt-in-private-hosted-catalog-review).

## Server configuration

Start with [`deploy/catalog_review.secrets.toml.example`](deploy/catalog_review.secrets.toml.example).
Merge it into the private `.streamlit/secrets.toml` in
the Streamlit launch directory. Fill the `[auth]` settings from a trusted OIDC
provider registration, use a unique strong random cookie secret, and register
the exact local callback (for example `http://localhost:8501/oauth2callback`).
Streamlit's OIDC login requires its `auth` extra. The example is inert: it has
blank auth settings and an empty moderator list. Never commit a filled copy.

Under `[catalog_review]`, add one `moderators` array entry per account. Each
entry contains exactly `iss` (the provider's HTTPS issuer) and `sub` (the stable
subject issued for this OIDC client, a printable ASCII string of 1–255
characters without leading or trailing whitespace). Use the exact values from
trusted provider records, not an email address or values supplied by the user.
Issuer paths, trailing slashes and case are not normalized. Missing, empty or
invalid lists deny access; one malformed entry denies the entire list.

Hosted mode uses only `[catalog_review_hosted]` for review permissions.
Its separate `invitees` and `moderators` lists have the same exact-pair format.
A valid invite cannot authorize moderation, and a moderator cannot submit
unless separately invited. Neither list is read from the browser.

## Integration boundary

The UI resolves `current_moderator()` for the selected mode on every protected page run and before each
protected read or write, including callbacks. Stop the protected path when it
returns `None`. The hosted submission adapter rechecks the invite immediately
before it opens the backend and calls `submit`, independently of form rendering.
Hiding UI alone is not authorization. The moderator adapter
reads only server-side `st.user` and `st.secrets`. The pure
`is_catalog_moderator(claims, allowlist)` function assumes its caller has already
established those trusted sources; never pass request or widget data to it.

The gate requires the actual boolean `True` for `is_logged_in` and an exact
allowlisted `(iss, sub)` pair. It does not use email, role, query parameters,
or client state. It does not log, display, cache, or persist raw claims or
credentials. The audit actor is `oidc-` followed by the SHA-256 digest of the
ASCII issuer, a NUL delimiter, and the ASCII subject. Streamlit owns authentication
and its session cookie; this gate does not validate tokens or add a session
expiration policy. Sign-in and sign-out require explicit clicks. No password
fallback is provided.

## Temporary hosted sign-in self-check

1. Keep the existing app invite-only. Schedule a short window with access
   limited to the owner; the setup screen doesn't identify the owner. Every
   hosted invitee with access can check only their own signed-in OIDC session.
2. Keep `[catalog_review_hosted]` absent or `enabled = false`, leave
   `GARMENT_CATALOG_REVIEW_DB` unset, and do not supply a database DSN or
   feedback allowlists. In the private host configuration only, use the
   default `[auth]` provider registered for the intended app and exact HTTPS
   `/oauth2callback` URL. Do not enable token exposure or paste credentials
   into this app, project files, or chat. Complete sign-in at the provider.
3. In the same private host configuration, temporarily set:

   ```toml
   [catalog_sign_in_setup]
   enabled = true
   ```

4. Open the private app using the intended owner account, select **Sign in with
   OpenID Connect**, then **Reveal my issuer and subject**. Compare the exact
   `iss` and `sub` with trusted records for that client. If a claim is missing,
   stop and check the provider. Do not substitute email, browser values, or
   a host role. Do not share or log the rendered values. The reveal displays
   only those two claims in the requesting session; it grants no access.
5. Select **Sign out**, close the diagnostic tab and remove the setup section
   or set `enabled = false`. Verify ordinary inspection returns with feedback
   still disabled. Any future feedback enablement is a separate step.

## Offline checks

From the repository root:

```powershell
.\garment_app\.venv-streamlit\Scripts\python.exe -m pytest garment_app/tests/test_catalog_review_auth.py
```

Tests use synthetic claims and in-process Streamlit runs. They do not contact an
identity provider or require real credentials.
