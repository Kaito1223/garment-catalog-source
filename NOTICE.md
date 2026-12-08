# Licenses and upstream attribution

This local serving candidate uses GNU Affero General Public License version 3
for the application and Ultralytics-derived detector integration. The full
license is in `LICENSE`, copied verbatim from the installed
`ultralytics-8.4.211.dist-info/licenses/LICENSE`. The installed distribution
metadata identifies Ultralytics version 8.4.211 and license AGPL-3.0.

Ultralytics YOLO is developed by Ultralytics and its contributors.
Upstream project: https://github.com/ultralytics/ultralytics
Documentation: https://docs.ultralytics.com
License information: https://ultralytics.com/license

The bundled garment detector is a fine-tuned Ultralytics YOLO derivative.
Its checkpoint was sanitized before this assembly to remove training history
and machine-specific metadata while preserving the verified serving payload.
This assembly copies that sanitized checkpoint without modifying it.

The bundled textile-pattern classifier is a fine-tuned derivative of Meta's
DINOv2 small base weights, with an application-specific classifier head and
adapted encoder layers. It is not an unmodified official Meta checkpoint.
DINOv2 attribution: Meta and the DINOv2 authors and contributors.
Upstream project: https://github.com/facebookresearch/dinov2
Base model: https://huggingface.co/facebook/dinov2-small
Base revision recorded in the unchanged classifier metadata:
`ed25f3a31f01632728cabb09d1542f84ab7b0056`.

The DINOv2 base weights are identified as Apache-2.0 by the upstream model
card. The full standard Apache License version 2.0 is included verbatim in
`licenses/Apache-2.0.txt`, obtained from
https://www.apache.org/licenses/LICENSE-2.0.txt.
The classifier's Apache-2.0 upstream attribution remains applicable within
this AGPL serving candidate. No Meta endorsement is implied.

Reference: Oquab et al., "DINOv2: Learning Robust Visual Features without
Supervision" (2023), https://arxiv.org/abs/2304.07193.

Runtime packages are installed separately using the unchanged requirements;
their distributions and their own notices are not vendored in this bundle.
This notice records the included model lineage and license texts. It does not
certify complete Corresponding Source or authorize publication or deployment.
