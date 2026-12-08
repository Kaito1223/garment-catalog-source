"""Transitive source components and fixed hash assignment without quota movements."""

import hashlib
from typing import Final

from camou_pipeline.schema import ImageId, Source, Split

SELECTION_SEED: Final = "benchmark-selection-42"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def components(sources: tuple[Source, ...]) -> tuple[str, ...]:
    """Connect ALL sources before filtering, including excluded bridge records."""
    parent = list(range(len(sources)))

    def root(index: int) -> int:
        while parent[index] != index:
            index = parent[index]
        return index

    owners: dict[str, int] = {}
    for index, source in enumerate(sources):
        keys = (
            f"sha:{source.sha256}",
            f"pixel:{source.pixel_sha256}",
            f"split:{source.split_group}",
            *(f"group:{x}" for x in source.source_groups),
        )
        for key in keys:
            if key in owners:
                a, b = root(index), root(owners[key])
                parent[max(a, b)] = min(a, b)
            else:
                owners[key] = index
    members: dict[int, list[str]] = {}
    for index, source in enumerate(sources):
        members.setdefault(root(index), []).append(source.sha256)
    names = {r: digest("|".join(sorted(set(ids)))) for r, ids in members.items()}
    return tuple(names[root(i)] for i in range(len(sources)))


def assign(component: str, seed: int) -> Split:
    fraction = int(digest(f"split:{seed}:{component}"), 16) / 2**256
    if fraction < 0.8:
        return "train"
    if fraction < 0.9:
        return "validation"
    return "test"


def freeze(ids: tuple[ImageId, ...]) -> tuple[ImageId, ...]:
    return tuple(sorted(ids, key=lambda x: digest(f"{SELECTION_SEED}:{x}"))[:30])
