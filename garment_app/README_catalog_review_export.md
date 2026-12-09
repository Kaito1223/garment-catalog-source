# Offline export of approved catalog textile crops

Run only as a trusted local operator with filesystem access to the private review
SQLite database and a private output directory. Neither path may be within the
repository, dataset directories, or served directories. Keep both out of any
web root, shared folder, or synchronized location. `--operator` is a local audit
identifier, not authentication or a credential. Do not expose this command or
the bundle through an application endpoint.

From the repository root in PowerShell, with existing private paths:

```powershell
$env:PYTHONPATH = '.;camou_pipeline/src'
$py = '.\camou_pipeline\.venv312\Scripts\python.exe'
& $py -m garment_app.export_catalog_review --root . --store 'D:\private-catalog\review.sqlite3' --output-dir 'D:\private-catalog\exports' --version crops-v1 --operator local-operator
```

The command accepts only the pinned canonical manifest, the six-label
`garment_catalog_six_20261209` manifest and audit, and the frozen legacy audit.
It verifies the complete metadata inventory and split inheritance before the
review store is opened. Do not regenerate those files to make a review pass.
A new snapshot requires separately reviewed metadata and new trusted pins.

Only currently approved, consented, conflict-free suggestions for the six pinned
catalog IDs are candidates. A crop must match a retained training source by raw
SHA-256, native RGB SHA-256, and dimensions. The operator process recomputes the
native integer XYXY crop without EXIF transposition, verifies the stored PNG
digest, and compares decoded RGB pixels exactly. It carries forward the pinned
training component without regrouping. Validation, test, quarantined and
conflicting sources cannot be exported. Held-out checks use the source/group
inventory and known hashes only; no held-out image or annotation files are
opened. Hash checks cannot establish general near-duplicate or subregion
exclusion beyond the pinned source grouping and recorded identities.

Unknown sources remain ineligible in canonical mode. Moderator approval is not
provenance or permission to add a source. The separate intake mode below does not
relax the canonical verifier.

The output is `catalog-review-<lowercase-version>.zip`, containing
`manifest.json` (`catalog_garment_crop_review_v1`) and only the eligible crop
PNGs. The manifest preserves the requested version and binds each crop to its
review revision, ID, hashes, native box, and unchanged training component.
There are no full source images, source paths, or annotation files in the ZIP.
The bundle is a private review artifact, not a canonical dataset update or a
training input. This command does not edit canonical files or train a model.

An existing bundle or already recorded version is not overwritten. Use a private
local filesystem supporting hard links: ZIP publication links the complete staged
file into place without replacing an existing file. If publication fails after
the database records an export, preserve the audit record and use a new version
after resolving the failure. Treat each bundle as a point-in-time snapshot;
before reuse, check that its approvals and consent still hold. See [offline
withdrawal and retention](README_catalog_review_retention.md) for affected-version
checks and incident follow-up. Do not feed these bundles into a job without a
separately reviewed intake and withdrawal gate.

## Local new-source intake

1. Pick a currently approved, conflict-free crop with an original available
   locally. Generate a draft into a **new private file**. This PowerShell 5.1
   example writes UTF-8 without a byte-order mark and refuses to overwrite a file.

   ```powershell
   $store = 'D:\private-catalog\review.sqlite3'
   $ledger = 'D:\private-catalog\intake-case-42.json'
   $draft = & $py -m garment_app.export_catalog_review --root . --store $store --prepare-case 42
   if ($LASTEXITCODE -eq 0) {
       $file = [System.IO.File]::Open($ledger, [System.IO.FileMode]::CreateNew)
       try { $bytes = [System.Text.Encoding]::UTF8.GetBytes(($draft -join "`n")); $file.Write($bytes, 0, $bytes.Length) }
       finally { $file.Dispose() }
   }
   ```

2. Leave `approval` and `inventory_sha256` unchanged. The draft binds the actual
   approval event, current case revision, suggestion, label, and exact source and
   crop identity. Set `original` to the absolute path of the **exact original
   bytes**, outside the repository and public locations. A crop, screenshot, or
   re-encoded original is not a substitute. Keep the row pending if unavailable.
3. A trusted operator records the reviewer ID, separately verifies training
   rights and training consent, and writes private evidence references in
   `rights_evidence` and `consent_evidence`. Training permission must cover the
   intended garment/textile classification use; submission consent alone does
   not qualify. Only `verified_for_training` passes, for both fields.
4. Review the source's origin and likely near duplicates against the pinned
   inventory and prior/adjoining intake records. Check known sessions, series,
   variants and source groups, not just filenames. Document what was checked
   and why the grouping is justified in `grouping_evidence`.
   - Use `independent_of_pinned_inventory` only with evidence of independence.
     Assign a stable local `source_group` shared by all related intake sources,
     and leave `known_links` empty. Keep the same group across export versions.
   - Use `linked_to_pinned_train` for a known relationship with a retained
     training component. Set `source_group` to `null` and list every known
     pinned hash, split group, source group, or component in `known_links`. The
     references must all resolve to one retained training component. Known exact
     canonical identities must use canonical export if eligible, not this mode.
   - Use `pending` if any link or independence is uncertain, and `excluded` for
     a held-out link or a disqualifying review. Neither is exportable. Keep these
     records private. Use a separate export ledger containing only cleared rows.
5. Export the cleared ledger. It may contain multiple cases drafted against the
   same inventory; include at most one record per case. Any unresolved, stale,
   or blocked listed case refuses the entire new-source version.

   ```powershell
   & $py -m garment_app.export_catalog_review --root . --store $store --output-dir 'D:\private-catalog\exports' --version intake-v1 --operator local-operator --adjudication $ledger
   ```

New-source mode exports only ledger-listed crops and uses the distinct
`catalog_garment_crop_new_source_v1` ZIP schema. It verifies original raw bytes,
native RGB and dimensions; it then checks the exact crop and known held-out,
quarantined and conflicted identifiers without opening held-out files. It does
not automatically prove independence, legal rights, consent, or absence of
near duplicates, and does not discover undisclosed links. These are explicit
human attestations, not guarantees. Only exact group conflicts inside the
export are checked automatically; operators reconcile groups across ledgers.
Keep the exact reviewed ledger bytes and underlying evidence privately: the
bundle contains their ledger digest and review summary, not paths, original
images, or evidence notes. File access is the trust boundary; reviewer IDs are
audit labels, not authentication. No UI, store schema, canonical data, or model
changes are required, and this bundle is not wired into training.

Fixture checks (no model, real review database, or held-out files required):

```powershell
& $py -m pytest -q garment_app/tests/test_catalog_review_intake.py garment_app/tests/test_export_catalog_review.py garment_app/tests/test_catalog_review.py
```
