"""Group review cases using exact source identity and native region overlap."""

from garment_app.catalog_review_sql import Row, Transaction, cell, returned_id
from garment_app.catalog_review_types import Box, CropIdentity, ReviewError, SourceImage


def source_id(db: Transaction, source: SourceImage) -> int:
    raw, rgb, (width, height) = source.raw_sha256, source.rgb_sha256, source.size
    existing = db.execute("SELECT id, width, height FROM source WHERE rgb = ?", (rgb,)).fetchone()
    alias = db.execute("SELECT source_id FROM source_raw WHERE raw = ?", (raw,)).fetchone()
    if alias is not None and (existing is None or alias[0] != existing[0]):
        raise ReviewError("Raw source digest conflicts with RGB identity")
    if existing is None:
        key = returned_id(db.execute("INSERT INTO source(rgb, width, height) VALUES (?, ?, ?) RETURNING id",
                                     (rgb, width, height)))
    else:
        key = cell(existing, 0, int)
        if (existing[1], existing[2]) != source.size:
            raise ReviewError("RGB source digest conflicts with stored dimensions")
    if alias is None:
        db.execute("INSERT INTO source_raw(raw, source_id) VALUES (?, ?)", (raw, key))
    return key


def identity(row: Row) -> CropIdentity:
    return CropIdentity(SourceImage(cell(row, "raw", str), cell(row, "rgb", str),
                                    (cell(row, "width", int), cell(row, "height", int))),
                        (cell(row, "x1", int), cell(row, "y1", int),
                         cell(row, "x2", int), cell(row, "y2", int)), cell(row, "digest", str))


def advance(db: Transaction, case_id: int) -> int:
    return returned_id(db.execute("UPDATE review_case SET revision = revision + 1 WHERE id = ? RETURNING revision",
                                  (case_id,)))


def overlapping_case(db: Transaction, source: int, box: Box) -> int:
    x1, y1, x2, y2 = box
    cases = tuple(db.execute("""
        SELECT DISTINCT c.id, c.closed_at FROM review_case c JOIN suggestion s ON c.id = s.case_id
        WHERE c.source_id = ? AND s.x1 < ? AND s.y1 < ? AND s.x2 > ? AND s.y2 > ?
        ORDER BY c.id
    """, (source, x2, y2, x1, y1)))
    if any(row[1] is not None for row in cases):
        raise ReviewError("This catalog review region is closed")
    if not cases:
        return returned_id(db.execute("INSERT INTO review_case(source_id) VALUES (?) RETURNING id", (source,)))
    primary = cell(cases[0], 0, int)
    if len(cases) > 1:
        revision = advance(db, primary)
        for case in cases:
            key = cell(case, 0, int)
            db.execute("""
                INSERT INTO event(case_id, revision, action, suggestion_id, explanation)
                SELECT c.id, c.revision, 'approval_reopened', s.id, 'Overlapping cases require a fresh decision'
                FROM review_case c JOIN suggestion s ON s.case_id = c.id
                WHERE c.id = ? AND s.status = 'approved'
            """, (key,))
            db.execute("UPDATE suggestion SET status = 'pending' WHERE case_id = ? AND status = 'approved'", (key,))
            if key != primary:
                merged_revision = advance(db, key)
                db.execute("UPDATE suggestion SET case_id = ? WHERE case_id = ?", (primary, key))
                db.execute("UPDATE review_case SET merged_into = ? WHERE id = ?", (primary, key))
                db.executemany("""
                    INSERT INTO event(case_id, revision, action, related_case_id, explanation)
                    VALUES (?, ?, ?, ?, 'Overlap connected previously separate cases')
                """, ((key, merged_revision, "merged_into", primary), (primary, revision, "merged_from", key)))
    return primary
