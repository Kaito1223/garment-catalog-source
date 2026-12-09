"""File contracts shared by the six-label catalog exporter and its consumers."""

from typing import Final, Literal

from camou_pipeline.schema import CLASSES, AnnotationLabel, Category, Frozen, Manifest, PatternLabel, Split

CatalogLabel = Literal[PatternLabel, "plain_clothing"]
CanonicalStatus = Literal["retained", "duplicate_pixels", "conflicting_interpretations"]
SplitOrigin = Literal["legacy_pixel", "new_component_hash", "mixed_legacy_splits"]
CATALOG_CLASSES: Final = (*CLASSES, "plain_clothing")
SPLITS: Final[tuple[Split, ...]] = ("train", "validation", "test")


class CatalogBox(Frozen):
    bbox: tuple[float, float, float, float]
    item_name: Category
    camouflage_label: CatalogLabel | None
    camouflage_exclusion: str | None
    primary_label: AnnotationLabel
    alternative_label: AnnotationLabel
    evidence: str
    confidence: str
    review_status: str
    annotation_path: str
    record_index: int
    annotation_index: int
    object_id: int


class CatalogImage(Frozen):
    id: str
    image: str
    sha256: str
    pixel_sha256: str
    width: int
    height: int
    component: str
    split: Split
    training_allowed: bool
    source_index: int
    boxes: tuple[CatalogBox, ...]


class CatalogManifest(Frozen):
    schema_version: Literal["garment_catalog_six_label_v1"] = "garment_catalog_six_label_v1"
    scope: Literal["catalog garment/textile classification"] = "catalog garment/textile classification"
    reference_status: str = "pending independent semantic review; not human ground truth"
    classes: tuple[CatalogLabel, ...] = CATALOG_CLASSES
    manifest_sha256: str
    legacy_audit_sha256: str
    seed: int
    images: tuple[CatalogImage, ...]


class LegacySource(Frozen):
    source_index: int
    sha256: str
    pixel_sha256: str
    component: str
    split: Split
    status: CanonicalStatus
    images: tuple[str, ...]
    annotations: tuple[str, ...]
    source_groups: tuple[str, ...]
    split_group: str


class LegacyAudit(Frozen):
    model_config = Manifest.model_config

    source_count: int
    listed_pairs: int
    sources: tuple[LegacySource, ...]


class CatalogSource(Frozen):
    source_index: int
    sha256: str
    pixel_sha256: str
    component: str
    split: Split | None
    legacy_splits: tuple[Split, ...]
    canonical_status: CanonicalStatus
    status: Literal[CanonicalStatus, "quarantined_mixed_legacy_splits"]
    images: tuple[str, ...]
    annotations: tuple[str, ...]
    source_groups: tuple[str, ...]
    split_group: str


class InvalidGeometry(Frozen):
    source_index: int
    annotation_path: str
    record_index: int
    annotation_index: int
    object_id: int
    bbox: tuple[float, float, float, float]


class Support(Frozen):
    images: int
    class_boxes: dict[CatalogLabel, int]
    null_boxes: dict[str, int]


class SplitSupport(Support):
    components: int
    class_components: dict[CatalogLabel, int]


class ComponentAudit(Support):
    split: Split | None
    origin: SplitOrigin
    legacy_splits: tuple[Split, ...]
    source_count: int


class CatalogAudit(Frozen):
    schema_version: Literal["garment_catalog_six_label_audit_v1"] = "garment_catalog_six_label_audit_v1"
    manifest_sha256: str
    legacy_audit_sha256: str
    seed: int
    source_count: int
    listed_pairs: int
    legacy_pixel_count: int
    source_status_counts: dict[str, int]
    sources: tuple[CatalogSource, ...]
    invalid_geometry: tuple[InvalidGeometry, ...]
    split_support: dict[Split, SplitSupport]
    components: dict[str, ComponentAudit]
