# CPU catalog preview

This separate entry point reuses `garment_app.predict.load_predictor`. It does
not start the old HTTP server, expose its feedback routes, train models, or save full uploads.
Only catalog product photos of clothing and textiles are in scope.

## Screen contract

Primary action: Analyze photo. Priorities: choose a product photo and minimum pattern score, find
the numbered box in the full photo, then choose a row and inspect its crop, labels and coordinates.
Required: upload limits, minimum pattern score (0-100, default 0), scope, provisional note, native orientation notice,
numbered boxes, item, Plain clothing and distinct Unsure labels, XYXY coordinates, retry guidance. Unchanged
photos retain native captions and the Native XYXY column. Resized results show original
and processed dimensions, the Processed XYXY column and processed-photo frame/crop
captions; coordinates and crops refer to processed pixels, not original-upload pixels.
The dimension and coordinate-system notice also appears when no garments are detected.
Left out by default: feedback and account controls. Also excluded: confidence percentages and sample predictions.
Primitives: Streamlit native uploader, integer slider, primary button, text, image, and result
single-row selectable dataframe; native theme and responsive spacing own widget styling. No custom CSS.
Overlay tokens: black and white double-contrast strokes, numbered white labels
on black; font size 18 native pixels, padding 4 pixels, stroke 3 pixels.
Layout: upload and analysis settings sit side by side on desktop and stack on mobile.
Results put the full photo first, with the selectable table directly above its crop detail
in the second column; on mobile these regions stack in that order. Streamlit main
owns vertical scroll. No fixed panels. The selectable table has its own bounded data
scroller and may scroll horizontally; the selected coordinates also appear as text above
the crop. External layout lookup skipped
because this task uses local files, tests, and local browser QA.

| State / cause | Visible | Next action | Work | Must not show |
| --- | --- | --- | --- | --- |
| No file | Limits and upload | Choose photo | None | Results |
| Chosen | Filename and Analyze photo | Analyze | None | Previous results |
| Cutoff changed | New minimum score and Analyze prompt | Analyze | Clear result and selection; no inference | Results from previous cutoff |
| Invalid | Specific validation error | Replace photo | Decode only | Model result |
| Loading | Loading CPU models / Analyzing photo | Wait | Local load/inference | Empty success |
| Busy | Another photo is being analyzed | Retry | No inference | Previous result |
| Failed | Model unavailable / prediction failed | Retry or contact operator | None | Empty success |
| Empty | No garments detected; try clearer photo; original/processed dimensions and coordinate system if resized | Replace photo | None | Whole-image fallback |
| Result | Numbered preview, selected crop, matching table; original/processed dimensions and coordinate system if resized | Select row, replace or clear photo | Selection rerun only; no inference | Verified truth claim |
| Disconnected | Streamlit connection status | Reconnect / reload | None | Claim of saved result |

Results retain processed RGB pixel bytes, processed size, original upload size and detections in the current Streamlit
session only. Selection reruns render these bytes without loading or running models.
The first crop appears by default; selecting a single table row changes it. Crops
use the predictor's floor-left/top, ceil-right/bottom geometry with no overlay or
resampling. Upload change/removal, cutoff changes, and every analysis attempt clear the result and
table selection before doing work, so decode/model/inference failure cannot show
stale success. No upload or result enters an application cache. Streamlit holds
upload and rendered media in transient server memory
for the active session; this is not a zero-retention transport guarantee. Remove
the upload or close the session to release framework references. With review
disabled there is no disk persistence or feedback store. There is no cross-session result cache. CPU model
resources alone are cached, with a nonblocking lock rejecting concurrent work.

## Opt-in local catalog review

Set `GARMENT_CATALOG_REVIEW_DB` to an operator-controlled absolute `.sqlite` or
`.sqlite3` path in an existing private local directory. Run with the loopback
address in the command below. Do not enable this on a hosted or proxied app.
Unset the variable and restart to hide correction and moderation and stop the
app accessing the DB. This does not delete prior records. Keep the DB and its
sidecar files outside served, synced, deployment and dataset directories.

The selected garment's native crop, exact source and crop hashes, immutable
box, catalog ID or proposed name, explanation and consent are stored locally only on submission.
The full upload and upload filename are not saved. Use garment or textile
product stills only, without people, private details, or other identifying
content in the crop. No in-app withdrawal or deletion is available; operators
are responsible for access, retention and deletion policies. Exact duplicates
reuse the existing suggestion. This is not near-duplicate detection.

The 49-entry catalog is separate from the model's label set. Search by label,
alias, country, or a supported group query such as `NATO`. **Unsure** saves
nothing. **Pattern not listed** saves a name proposal for moderator review,
not a label that can be approved or exported for training. A pending proposal
in the same case blocks export until resolved. Resized previews remain viewable but cannot
be submitted, because their boxes are in processed rather than native pixels.
Approval is local moderation, not a training export or a model update.
For eligible approved crops, see the [offline export guide](README_catalog_review_export.md),
including the separate new-source intake and its manual rights and grouping checks.

Moderation is separate from submission. See [moderator setup](README_catalog_review_auth.md)
for OIDC and the exact issuer/subject allowlist. Only moderators can see the
queue, crops, explanations, counters and history or record a decision. A
competing decision or submission can make a review stale; reopen the current
case before deciding again. Reject an existing approval before replacing it.

Layout: correction follows the selected crop; moderation is a separate native
view selected in the sidebar. Streamlit main owns vertical scroll; native
tables may scroll independently. The existing Streamlit theme and controls
remain the visual reference. No new CSS, metric tiles or export controls.

| State | Visible | Next action | Work | Must not show |
| --- | --- | --- | --- | --- |
| Review disabled | Original inspection | Analyze or inspect | No review or auth access | Review controls |
| Native selected crop | Search, catalog label, explanation and consent | Submit correction | Save only after explicit consent | Editable geometry |
| Resized or provenance missing | Submission unavailable with reason | Inspect only | No write | Native identity claim |
| No match or unsure | No eligible label | Change search or leave unsent | No write | Substitute label |
| Pattern not listed | Name, explanation and consent | Submit name proposal | Save non-training proposal | Automatic catalog promotion |
| Saved or duplicate | Receipt or existing suggestion notice | Continue inspection | One transactional submit | Claim of model update |
| Signed out or denied | OIDC sign-in or denied notice and sign-out | Sign in or switch account | No queue or DB reads | Review data |
| Authorized | Counts, case, selected crop, conflict and revision | Record decision | Authenticated reads, explicit write | Override or export |
| Stale | Current case and retry notice | Reopen and review the current revision | No stale write | Success for stale decision |
| Storage unavailable | Error and retry guidance | Retry or contact operator | No inferred empty queue | Database path or secrets |

Primary actions are **Submit correction** for the selected crop and **Approve**
for a pending, approvable suggestion; rejection is a separate explicit action.

## Opt-in private hosted catalog review

Feedback remains off by default. This is for a separate, access-restricted
HTTPS instance, not the published preview. Streamlit visibility is not the
authorization boundary. Do not copy any review secrets to the published app.

1. Follow the [private PostgreSQL setup](README_catalog_review_postgres.md).
   Apply migrations offline, install the optional backend requirements in the
   private app environment, and provision a dedicated non-owner server login
   with only the `catalog_review_app` group. Restrict network access to the
   server. The app always uses that group and `verify-full` TLS; do not use
   an operator/admin login, browser role, API key, or local test mode.
2. Leave `GARMENT_CATALOG_REVIEW_DB` unset. In private server secrets, configure
   `[auth]` for the trusted OIDC client, including the exact HTTPS
   `/oauth2callback` for this instance. Use a unique random cookie secret and
   leave token exposure unset. See the [inert example](deploy/catalog_review.secrets.toml.example)
   and [OIDC rules](README_catalog_review_auth.md).
3. Configure `[catalog_review_hosted]` with `postgres_dsn`, `invitees` and
   `moderators`. Both lists take exact `{ iss = "…", sub = "…" }` pairs. Neither
   list grants the other permission, and the local moderator list is ignored
   in this mode. Keep DSN and lists server-only. Set `enabled = true` only after
   reviewing access, consent and retention for that private instance. Missing
   or false enablement does not select Postgres. Explicit hosted enablement
   plus a local DB setting disables review instead of selecting either store.

Only invited signed-in accounts can submit a native crop with explicit consent.
Only signed-in moderators can read or decide cases. Hosted submissions do not
display case IDs or whether an identical suggestion already existed. Catalog
product stills only: no people or identifying details. The store keeps the
selected crop and its provenance, not the full upload, filename or raw OIDC
claims. Operators own retention and deletion, including DB backups. Disable
hosted review by setting `enabled = false` and restarting; this does not delete
records. Restart after config or credential changes. Remove an account from
the relevant list to revoke that permission; signing out in one Streamlit
session does not sign it out of other existing sessions.

## Local setup and run (PowerShell, repository root)

Python 3.12 is required by the existing predictor's imports. Keep the environment
isolated; do not install into the shared pipeline environment.

```powershell
uv venv --python 3.12 garment_app/.venv-streamlit
uv pip install --python garment_app/.venv-streamlit/Scripts/python.exe -r garment_app/requirements.txt
$env:PYTHONPATH = "$PWD;$PWD\camou_pipeline\src"
.\garment_app\.venv-streamlit\Scripts\python.exe -m streamlit run garment_app/streamlit_app.py --server.address 127.0.0.1 --server.headless true --server.maxUploadSize 8 --browser.gatherUsageStats false
```

Open http://127.0.0.1:8501. For a smaller local install only, an isolated venv
can inherit the already installed pipeline packages via
`uv venv --python .\camou_pipeline\.venv312\Scripts\python.exe --system-site-packages garment_app/.venv-streamlit`,
then install `streamlit` into that isolated venv. This leaves the parent unchanged.

Defaults are the actual local artifacts:

- `camou_pipeline/artifacts/garment_detector_six_retrain_20261209/fit/weights/best.pt`
- `camou_pipeline/artifacts/garment_pattern_dinov2_catalog6_20261209/runs/all_train_v1/`

Set `GARMENT_DETECTOR_PATH` and `GARMENT_PATTERN_ARTIFACT` to operator-controlled
local bundle locations. Relative paths resolve from repository/bundle root,
independently of launch directory. Restart after replacing artifact content.
Paths are never accepted from an uploaded file or browser input. Missing files
produce a setup error; the app never downloads a model or falls back to another
classifier. To roll back to the previous detector and five-label DINOv2, set both
paths and restart Streamlit:

```powershell
$env:GARMENT_DETECTOR_PATH = "camou_pipeline/artifacts/garment_detector_detail_20261208/train_512_b8/fit/weights/best.pt"
$env:GARMENT_PATTERN_ARTIFACT = "camou_pipeline/artifacts/garment_pattern_dinov2_web_20261208"
```

To select the older ResNet instead:

```powershell
$env:GARMENT_PATTERN_ARTIFACT = "camou_pipeline/artifacts/garment_pattern_full_candidate_20261207"
```

Unset `GARMENT_DETECTOR_PATH` and `GARMENT_PATTERN_ARTIFACT` and restart to restore
the new defaults.

Predictor settings stay unchanged: CPU, detector image size 320, threshold 0.25,
maximum 100 detections. The default DINOv2 returns argmax without rejection in
the order `berezka`, `ttsko`, `vsr93`, `vsr98`, `emr`, `plain_clothing`. The last
label displays as **Plain clothing** and is not an abstention. Scores are not
calibrated probabilities. Selecting the
old ResNet artifact preserves its saved acceptance threshold and null abstention.
The detector was trained at 512. The existing [paired validation report](../camou_pipeline/artifacts/garment_detector_six_retrain_20261209/paired.json)
records incumbent versus retrained item box mAP50–95 of 0.1702 vs 0.1870 at 320,
and 0.2057 vs 0.2262 at 512. Those validation AP figures use a 0.001 ranking
floor, not the app's 0.25 cutoff, and do not measure app accuracy. The classifier's
[paired validation report](../camou_pipeline/artifacts/garment_pattern_dinov2_catalog6_20261209/runs/paired_val_v1/paired_val_corrected.json)
measures native crops, not detector output; its six-way macro F1 is not directly
comparable to a five-way head on six-class truth. No held-out scoring is needed to run the app.
Native orientation is preserved without EXIF transpose. JPEG, PNG and still WebP
uploads must be nonempty and at most 8 MiB encoded, 24 million source pixels and
12,288 pixels per side. Photos above the processing limits are proportionally
resized to at most 8 million pixels and 8192 pixels per side before inference.
Photos already within both processing limits keep their dimensions and pixels.
RGB reconstruction discards metadata. `decode_upload_with_size(raw)` returns the
processed image and original `(width, height)`; the app owns the returned image
with a context manager and records `Inspection.source_size` by keyword. Its
optional trailing default is `None` for existing inspection callers. The adapter
does not start the old server or its feedback/pending-image machinery.

### Optional DINOv2 abstention

Keep both `GARMENT_DINOV2_MIN_SCORE` and `GARMENT_DINOV2_MIN_MARGIN` unset
unless explicitly testing an operator policy. Score and margin thresholds have
not been validated for the six-way head; do not carry over five-way cutoffs as
validated settings. No threshold tuning was performed for this switch.
An operator can opt in by setting **both** environment variables to explicit
finite numbers in `[0, 1]` before starting the local Streamlit app. A missing
partner, empty value, non-number, NaN, infinity or out-of-range value is a setup
error; it never silently disables rejection.

The score is the largest softmax output for the selected checkpoint. The margin is that score
minus the second largest output. A crop receives a named label only when score
is at least the score minimum **and** margin is at least the margin minimum.
Equality is accepted; a lower value returns Python `None` (JSON `null`), displayed
as `Unsure`. Tied maxima retain the existing first-label argmax if accepted.
Unsure can mean low evidence or ambiguity; it does not prove that the pattern is
outside the database. This policy applies only to catalog textile crops.

The policy is application configuration, independent of checkpoint metadata.
Do not edit or rehash either artifact. Runtime output reports
`artifact_decision` as `six_way_argmax_no_abstention` for the six-label checkpoint
or `five_way_argmax_no_abstention` for the older DINOv2, and reports
`decision="score_margin_abstention"` when a
policy is active. The cached Streamlit resource identity includes both effective
minima. Restart after changing operator environment variables. ResNet ignores
this DINOv2 policy and retains its saved acceptance threshold.

Direct Python callers can pass `DinoPolicy(min_score=..., min_margin=...)` as
the optional third argument of `load_predictor`, or the second argument of
`pattern_runtime.load_classifier`. Omitting it preserves no-rejection DINOv2
behavior; these APIs do not implicitly read environment variables.

### Viewer minimum pattern score

The editable native **Minimum pattern score** slider appears above **Analyze
photo**, ranges from 0 to 100 in integer steps, and defaults to 0. Its value is
divided by 100 for inference. Zero adds no cutoff and preserves the existing
classifier decision. A nonzero value adds a score floor for either classifier;
it cannot relax the saved ResNet threshold or the operator's DINOv2 score and
margin policy. Equality at the floor is accepted. Scores are not calibrated
probabilities, so this control is not a probability or accuracy target.

Changing the slider clears the displayed result and table selection immediately
and prompts **Analyze photo** again; it does not run inference automatically.
The next analysis reuses the cached models, whose artifact/policy identity is
unchanged. Without an upload, Analyze photo stays disabled. Abstentions are
displayed as **Unsure** in both the table and crop detail. Unsure does not mean
non-camouflage and is not proof that a pattern is outside the database.

## Minimum future deployment bundle

No deployment or publication is authorized by these instructions. Before any
upload, the owner must choose destination and visibility and review artifact
licensing, checkpoint trust, and host memory capacity. Never upload the working
tree wholesale. Build a clean bundle with these relative paths only:

- `garment_app/streamlit_app.py`, `garment_app/streamlit_preview.py`,
  `garment_app/requirements.txt` and this instruction file. The entry point
  also imports `streamlit_catalog_review.py`, `catalog_patterns.py`,
   `streamlit_review_access.py`, `catalog_review_auth.py`, `catalog_review.py` and its `catalog_review_*` support
  modules. Do not configure `GARMENT_CATALOG_REVIEW_DB` on a hosted app.
- Existing predictor import closure: `garment_app/predict.py`, `pattern_runtime.py`,
  `dinov2_runtime.py`, `dinov2_policy.py`,
  `fit_detector.py`, `fit_pattern.py`, `export_dataset.py`, `pattern_feedback.py`,
  `web.py`, `review_feedback.py`; and
  `camou_pipeline/src/camou_pipeline/__init__.py`, `data.py`, `schema.py`,
  `splitting.py`.
  These imported fitting modules define types/functions; importing does not fit.
- Only the selected detector `best.pt` and selected classifier artifact files,
  at the default paths above or operator-configured paths. Preserve classifier
  metadata and audited hashes; never replace the artifact with a pickle module.
  The six-label checkpoint requires its intact sealed directory: `metadata.json`,
  `SHA256SUMS.json`, `config.json`, `model.pt`, `candidate_model.py`,
  `catalog_export.py`, `protocol.json`, `epochs.json`, `requirements.txt`, and
  `verification.json`. The runtime validates the seal and every payload hash,
  pins the config and protocol hashes, and never executes artifact Python. The
  older DINOv2 retains its separate metadata and four hashed payload files
  (`config.json`, `model.pt`, `inference.py`, `requirements.txt`). Both use only `encoder` and `head`
  tensor maps, loaded with `weights_only=True` on CPU and strict state keys.
  Preserve `SHA256SUMS.json` and `verification.json` as release audit receipts.
  The application requires finite FP32 weights, the official small encoder shape,
  fixed label order, and exact preprocessing/module mapping. Transformers 4.44.2
  and safetensors 0.4.5 are included in runtime requirements. Native serving is
  FP32; the training-only frozen prefix cache was FP16. Whole crop and central
  60 percent are bicubic black-letterboxed to 224, ImageNet normalized, then
  concatenated as whole CLS/patch mean followed by center CLS/patch mean.
- Required `.streamlit/config.toml` from `garment_app/deploy/config.toml.example`,
  copied to the clean bundle root. Do not copy the loopback address into cloud
  configuration; it belongs to the local launch command.
- Required Linux `packages.txt` from `garment_app/deploy/packages.txt.example`,
  copied to the clean bundle root for OpenCV's native runtime libraries.

For Community Cloud select Python 3.12 and entry point
`garment_app/streamlit_app.py`. The adjacent `requirements.txt` supplies runtime
dependencies, including CPU PyTorch wheels. The entry point adds the bundle root
and package `src` to its import path. Configure artifact environment variables
through the eventual host's operator settings if using alternate paths; no
credentials are required for the inspect-only preview. Test the clean bundle locally first.
Do not include `final_data`, exports, training runs, pretrained caches, feedback,
venvs, QA photos, or credentials. Existing `web.py` is an import dependency only;
its HTTP and feedback routes are never started or wired into Streamlit.

The previous ResNet classifier accepted 126/137 ambiguous validation crops; its named
selective accuracy estimate used the threshold-selection split and is optimistic.
Scores are not calibrated probabilities. The detector remains provisional;
neither artifact establishes independent human ground truth or hosted readiness.

## Checks

```powershell
$env:PYTHONPATH = "$PWD;$PWD\camou_pipeline\src"
.\garment_app\.venv-streamlit\Scripts\python.exe -m pytest garment_app/tests/test_streamlit_preview.py garment_app/tests/test_streamlit_inspection.py garment_app/tests/test_streamlit_catalog_review.py
```

A fresh runtime install needs test tools separately before that check:
`uv pip install --python garment_app/.venv-streamlit/Scripts/python.exe pytest==8.4.2`.
The server upload cap is required even though inference independently rejects
encoded inputs above 8 MiB: without the server setting, larger unsubmitted
uploads can occupy framework memory. The app does not claim to bound memory
across an unlimited number of sessions.

## Inspection UI evidence (2026-12-08)

Streamlit 1.68.0 on loopback `127.0.0.1:8502`, default DINOv2 and the existing
CPU predictor, analyzed `final_data/image/berezka/berezka5.jpg` without modifying
the source. It returned 16 detections. A real click on the second dataframe row
changed the detail to Box 2, trousers, pattern berezka: native 423 x 341 crop from
the 1280 x 853 photo. Desktop 1440 and mobile-width 390 screenshots are in
`qa_streamlit/inspection-desktop-second.png` and `inspection-mobile-second.png`.
The mobile columns stack, and document horizontal overflow was false. These are
viewport screenshots scrolled to the inspected content, not whole-document captures
(Streamlit owns an internal main scroller). The dataframe remains horizontally
scrollable on narrow screens. No duplicate fallback control was added.

Replacing the analyzed upload with invalid PNG bytes immediately removed its
results before submission; submission showed the decode error with zero result
images. Evidence: `inspection-desktop-error.png`, `inspection-mobile-error.png`.
Pre-edit and empty after screenshots use the `inspection-*-before.png` and
`inspection-desktop-empty-after.png` names. QA screenshots are local evidence,
never app persistence or part of the deployment bundle.

Focused tests: 13 passed, covering existing boundaries/CPU lock, outward native
crop geometry and pixels, retained reruns without another model call, removal,
and failed-retry clearing. Model calls are replaced only in the AppTest tests;
the browser success used real artifacts. Full keyboard selection, both themes,
contrast, 320px/text-spacing stress, loading/busy/model-unavailable captures and
cross-session browser isolation remain unverified. WCAG 2.2 AA is not certified.
`uvx basedpyright --project garment_app/pyrightconfig.json` returned zero errors
and warnings. Editor diagnostics were clean for the two implementation files;
test-file editor diagnostics still report unresolved workspace/Streamlit imports
despite the configured standalone check passing. The first desktop selection
capture caught an intermediate rerun frame; it was replaced after both caption
and loaded image confirmed the 423 x 341 crop. The final desktop capture includes
the selected second row and matching detail together.

## Historical local evidence and remaining gates

On this Windows machine, the isolated environment used Streamlit 1.68.0 and
inherited the existing PyTorch 2.5.1+cu118 installation; inference explicitly
ran on CPU. The pinned CPU-wheel clean install and Linux hosting remain untested.
Ten boundary/concurrency/overlay tests passed. Standalone basedpyright with
`garment_app/pyrightconfig.json` returned zero errors and warnings; the editor
LSP retained unresolved workspace imports and did not pick up that configuration.

Historical evidence below used the previous ResNet classifier. It does not
verify either DINOv2 checkpoint.

`qa_streamlit/cpu-smoke.json` records actual artifact loading and a generated
flat shirt silhouette: 0.51 seconds load, 0.19 seconds inference, zero detections.
Process RSS was 391.8 MiB before model load, 470.4 MiB after load, 525.3 MiB after
inference. These are one-process resident observations, not peak memory or cloud
capacity guarantees. `qa_streamlit.py` is an optional local evidence generator
and requires `psutil`; it is not part of the deployment bundle.

The real browser uploaded that synthetic image and displayed the empty result
and native preview. It then uploaded invalid PNG bytes after model initialization
and displayed the decode error, with no prior result. Ultralytics patches
`Image.open`; retaining the original Pillow decoder avoids its optional HEIF
fallback on invalid input. No canonical photos were submitted in this exercise.
Screenshots are under `garment_app/qa_streamlit/`. Invalid state was captured at
390 and 1440 widths in both themes; no horizontal document overflow was found.
The successful nonempty detection/table path is unit-tested for rendering
geometry but has not been exercised with a real catalog product photograph.
Model-unavailable and prediction-failure notices are traced, not browser-executed.

| Accessibility check | Result | Evidence / limitation |
| --- | --- | --- |
| Contrast | UNVERIFIED | Native theme captures exist; no contrast audit |
| Focus | UNVERIFIED | Full keyboard focus sequence not captured |
| Target size | UNVERIFIED | Native uploader has 14-20 px icon targets; spacing exception not audited |
| Keyboard | UNVERIFIED | Upload and submit exercised through browser automation, not full keyboard walk |
| Reflow / text spacing | PARTIAL | No overflow at 390/1440; 320 and text spacing stress unrun |
| Dragging / authentication / help / entry | PARTIAL | File chooser alternative exists; no authentication; help position stable |
| State-stable controls | UNVERIFIED | No complete state box comparison |
| System / surfaces | PASS | Native Streamlit primitives; no custom CSS or decorative materials |

WCAG 2.2 AA is not certified. Full independent visual QA, nonempty real product
photo exercise, clean deployment install, and host memory testing remain release
gates before any hosted launch.
