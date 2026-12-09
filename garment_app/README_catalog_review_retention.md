# Offline withdrawal and retention for catalog textile feedback

Use only as an authenticated local OS operator authorized to read and write the
private SQLite store. Filesystem ACLs are the authorization boundary;
`--operator` is a non-identifying audit label, not a credential. Do not expose
this command or its output through the web app. Use an existing local file
outside the repository, canonical datasets, served folders, and shared or synced
locations. Stop the review app and pause exports and any downstream jobs before
maintenance. Do not use old application code or a restored pre-withdrawal database
to resume review or export.

From the repository root in PowerShell, substitute your authorized private path
and case ID. Run without `--apply` first; this does not migrate or change records.

```powershell
$py = '.\camou_pipeline\.venv312\Scripts\python.exe'
$store = 'D:\private-catalog\review.sqlite3'
$withdraw = @('--store', $store, '--operator', 'local-operator', '--withdraw-case', '42')
& $py -m garment_app.retain_catalog_review @withdraw
# Review the case ID, revision and affected_versions. Copy only this plan's confirmation.
& $py -m garment_app.retain_catalog_review @withdraw --apply '<confirmation-from-dry-run>'
```

Withdrawal closes the entire **current case** and all its suggestions, including
pending alternatives, rejected suggestions, merged-in suggestions, and nontraining
proposals. Resolve a merged ID to its current case in the trusted review records
before planning; the command never redirects automatically. Whole-case closure
prevents scrubbing a conflicting suggestion from silently unblocking an approval.
New submissions with an overlapping native region of the same exact RGB source
are refused, including re-encodings. Different RGB identities or non-overlapping
regions are not matched; coordinate shifts and near duplicates require operator
review. Do not automatically widen the scope to unrelated catalog feedback.

```powershell
$purge = @('--store', $store, '--operator', 'local-operator', '--purge-before', '2026-01-01', '--limit', '25')
& $py -m garment_app.retain_catalog_review @purge
# Review this batch before applying it.
& $py -m garment_app.retain_catalog_review @purge --apply '<confirmation-from-dry-run>'
```

Choose the cutoff under your authorized retention policy and check any retention
holds before apply. Purge includes open current cases of any suggestion status
whose last review event is strictly before midnight UTC on the supplied date;
exporting does not renew retention. Undated legacy cases require explicit
withdrawal. Batches are ordered by case ID and limited to 1–100 cases (default
100), not by bytes. Apply requires a nonempty matching preview bound to the store,
operator, selector, current case revisions and affected export versions. On a
stale or empty plan, preview again and review any changes before applying.
Schema migration and scrubbing commit atomically on apply.

The store clears crop bytes, crop digest, explanations (including copied review
history), proposed names, catalog labels, and affected export rows' source-group
labels. It retains case/suggestion IDs, source hashes and native geometry to block
exact-source overlap, plus revision/event/actor/timestamp and export-version links
for private audit. It does not expose a closed crop in case details, exports or
new-source intake drafts. SQLite secure deletion is enabled for scrubbing ordinary
tables; this is not forensic erasure of journals, WAL, snapshots, disk remnants,
or backups. Use your approved SQLite maintenance and media-disposal procedures;
do not manually delete SQLite journal files. Separately handle originals and intake
ledgers, which live outside this database and are not modified by the command.

## Previously recorded versions and downstream artifacts

`affected_versions` identifies every recorded version containing a selected
suggestion, even when it was exported under a now-merged case ID. A recorded
version may not have a ZIP if publication failed. A ZIP already published stays
unchanged. Keep the affected-version list private and quarantine those versions,
including copies. Inventory staged datasets, downstream jobs, caches, backups,
and trained artifacts by version; stop or invalidate use and follow your approved
deletion, expiry, restore, or replacement procedure. Reconcile prior withdrawals
before using any restored backup. Retraining or retiring derived models is a
separate decision; deleting a crop from the store does not remove its influence.

```powershell
& $py -m garment_app.retain_catalog_review --store $store --check-version crops-v1
```

The check exits nonzero for unknown or retention-blocked versions. Success only
means no recorded closure was found in that store. It is not approval, provenance,
rights, or consent verification, and it is not a lease for future use. No training
job consumes these bundles in this workflow. Any future job must fail closed on
unknown or blocked versions and coordinate with maintenance before reuse. This
tool cannot revoke copies or jobs outside the local store.
