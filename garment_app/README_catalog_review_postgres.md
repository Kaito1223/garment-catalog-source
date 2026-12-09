# Private PostgreSQL catalog review backend

The backend is wired into the separately configured [private hosted review mode](STREAMLIT.md#opt-in-private-hosted-catalog-review).
The local Streamlit SQLite mode and offline SQLite commands remain available. Use only garment and
textile product stills, without people or identifying details. Store native PNG
crops after explicit consent, not original uploads, filenames, or identity claims.

## Migration and access contract

On a fresh namespace, apply all files under `catalog_review_migrations/` in
order in one transaction, as an administrative migration identity that owns the
schema and can create roles. Each file has its own `BEGIN;` and `COMMIT;`:
when assembling the batch, omit those per-file lines, wrap the ordered SQL in
one `BEGIN;` and `COMMIT;`, and configure the client to stop and roll back on
any error. Do not commit `002` separately from `003`. The application does not
create or migrate database objects at runtime, and the migrations do not import
SQLite data.

| Migration | Objects |
| --- | --- |
| `001_private_namespace.sql` | `catalog_review_private`, `catalog_review_app` and `catalog_review_operator` NOLOGIN group roles |
| `002_review_schema.sql` | `schema_state` (version 1 and store UUID), `source`, `source_raw`, `review_case`, `suggestion`, `event`, `export_version`, `export_row` |
| `003_review_rls.sql` | Enables row-level security on all eight tables; policies allow only the app and operator operations already covered by the SQL grants |

Keep the schema out of Supabase's exposed schemas and realtime publications.
Do not grant either group role to browser/API roles. Use distinct dedicated
non-owner server logins: grant only the app group to the app login and only the
operator group to the offline operator login, allowing `SET ROLE`. Give neither
login administrative privileges. The app group cannot access the export ledger
or change stored crop bytes; the operator group cannot submit new suggestions.
Never connect as an administrator or use a Supabase API key here.

Install the optional dependency from `requirements-catalog-review-postgres.txt`
in the server environment as a separate, authorized environment change.
Pass the DSN from server-only secret configuration, never request inputs, source
control, command-line args, or a browser. Supply explicit `host`, `dbname` and
`user`, and `sslrootcert` for the deployment CA if required. The driver enforces
`verify-full`, with no caller override. Use a direct endpoint or a verified
session endpoint, with network access restricted to the server. `local_test=True`
disables TLS only for numeric loopback in a disposable local environment.

For the private Supabase-backed preview, v1.4.2 ships the public
[Supabase Root 2021 CA](deploy/supabase-prod-ca-2021.crt), downloaded from the
[Supabase Database Settings certificate link](https://supabase-downloads.s3-ap-southeast-1.amazonaws.com/prod/ssl/prod-ca-2021.crt).
The SHA-256 of the PEM file is
`700723581420dd1ac98fd7e9ac529f0ef210eadcaf87fc868a3ad7d114c2f3b7`.
In the hosted server-only DSN, use this absolute path rather than OS trust:

```text
sslrootcert=/mount/src/garment-catalog-preview/garment_app/deploy/supabase-prod-ca-2021.crt
```

Keep `verify-full` and keep feedback disabled pending hosted verification. A
successful local certificate and hostname check does not establish the cause of
the v1.4.1 hosted connection failure.

## Python seams

- `CatalogReview(PostgresStore(dsn), catalog_ids)` uses the same server-side
  validation, native geometry, exact RGB grouping, deduplication and moderator
  methods as `CatalogReview(path, catalog_ids)`. No connection is opened until
  a method needs one. Do not construct `ModeratorPrincipal` from client data.
   The hosted Streamlit caller checks a trusted invite on **every** submission
   before calling `submit` and separately checks moderator authorization for
   protected reads/decisions. Possession of an invitation does not confer moderation.
- Offline only: construct `PostgresStore(dsn, role="catalog_review_operator")`.
  `maintain(Operation(...))` previews or applies withdrawal/retention. The
  operator field is an audit label; database login and offline access provide
  authorization. Apply rechecks the store UUID, case revisions and affected
  versions. If restoring or cloning the database, reconcile withdrawals and
  rotate the store UUID before accepting new confirmations.
- Offline only: use `CatalogReview(operator_store, catalog_ids).export(...)`
  with trusted, pinned provenance. `check_version(version)` is a point-in-time
  closure check. `publication_guard(version)` holds the writer lock around the
  final atomic publish of a pre-staged private bundle. An already published
  bundle is not revoked. PostgreSQL CLI and ZIP/intake wiring are not included.

## Limits and failure behavior

One bounded connection per operation; reads share a repeatable snapshot per
operation. The application serializes all review writes, exports, withdrawal and
publication through a single transaction-level advisory lock. No other writers
should touch these tables. Lock acquisition is capped at 5 seconds; statements
at 15 seconds; idle transactions at 20 seconds; application transaction work
has a 30-second budget checked at SQL boundaries and before commit. Trusted
export verifier callbacks must be bounded and must not reenter the store.

The server's `Catalog review PostgreSQL failure` event reports the failure stage
(`connection`, `transaction_init`, or `query`, which includes transaction
completion), the driver exception class, and a five-character SQLSTATE or
`unavailable`. Reviewers still see the existing redacted message. A connection
failure without SQLSTATE does not establish a TLS or login failure. Share only
these diagnostic fields, not raw driver messages, connection settings, identity
claims, or review data.

Native PNG size is capped at 8 MiB per suggestion. Identity sequences reserve
at most 1,024 sources, cases and suggestions each, 4,096 raw aliases, 16,384
events and 256 export versions. Rollbacks can consume slots. Exhaustion fails
closed; choose capacity and maintenance scheduling before opening invitations.
An export is capped at 1,000 rows and 64 MiB and loads candidate crop bytes one
at a time. Retention batches remain capped at 100 cases. These are logical
limits, not a disk/WAL/backups quota or a denial-of-service guarantee. Set a
database connection limit and monitoring outside the application. Closure clears
live crop data, but old row versions, WAL, replicas, backups and exports can
still contain it. Follow the retention policy for those copies separately.

## Local integration checks

Use a **fresh, disposable local cluster**, not a shared or remote database. Set
`CATALOG_REVIEW_TEST_DSN` privately to an existing empty database named
`catalog_review_test_*`, using a numeric loopback host and a local test admin
that can create the migration roles and assume them. The fixture applies the
migrations once and leaves cleanup to the owner of the disposable cluster.

```powershell
.\garment_app\.venv-streamlit\Scripts\python.exe -m pytest -q garment_app/tests/test_catalog_review_postgres.py
```

The tests skip without that DSN. No system or package setup is automatic. The
fixture checks RLS and privileges on the local cluster; it does not verify a
hosted configuration or TLS endpoint.
