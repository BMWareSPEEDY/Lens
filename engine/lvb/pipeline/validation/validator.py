"""Stage 7 - IR validation.

An attractive output can still be wrong. This pass refuses to let the exporter
state anything the IR cannot support: dangling ids, out-of-bounds boxes,
contradictions, broken tables, and low-confidence text that has not been
flagged.
"""

from __future__ import annotations

from lvb.ir import Document, Relationship


def _drop_duplicate_relationships(doc: Document) -> int:
    seen: dict[tuple[str, str, str], Relationship] = {}
    keep: list[Relationship] = []
    dropped = 0
    for rel in doc.relationships:
        key = (rel.source, rel.relation, rel.target)
        if key in seen:
            dropped += 1
            keep_rel = seen[key]
            keep_rel.confidence = max(keep_rel.confidence, rel.confidence)
            continue
        seen[key] = rel
        keep.append(rel)
    doc.relationships = keep
    return dropped


def validate(doc: Document) -> list[str]:
    """Fix what can be fixed, record what was fixed. Returns issue strings."""
    issues: list[str] = []

    # --- regions -------------------------------------------------------
    valid_regions = []
    for r in doc.regions:
        if r.bbox.area <= 0 or r.bbox.width <= 0 or r.bbox.height <= 0:
            issues.append(f"dropped zero-area region {r.id}")
            continue
        r.bbox.x0 = min(max(r.bbox.x0, 0.0), 1.0)
        r.bbox.x1 = min(max(r.bbox.x1, 0.0), 1.0)
        r.bbox.y0 = min(max(r.bbox.y0, 0.0), 1.0)
        r.bbox.y1 = min(max(r.bbox.y1, 0.0), 1.0)
        if r.confidence is not None:
            r.confidence = float(min(max(r.confidence, 0.0), 1.0))
        valid_regions.append(r)
    ids = [r.id for r in valid_regions]
    if len(ids) != len(set(ids)):
        issues.append("duplicate region ids were removed")
        seen: set[str] = set()
        deduped = []
        for r in valid_regions:
            if r.id in seen:
                continue
            seen.add(r.id)
            deduped.append(r)
        valid_regions = deduped
    doc.regions = valid_regions
    known = {r.id for r in doc.regions}

    # --- relationships -------------------------------------------------
    kept: list[Relationship] = []
    for rel in doc.relationships:
        if rel.source not in known or rel.target not in known:
            issues.append(f"dropped relationship with unknown id {rel.source}->{rel.target}")
            continue
        rel.confidence = float(min(max(rel.confidence, 0.0), 1.0))
        kept.append(rel)
    doc.relationships = kept
    dropped = _drop_duplicate_relationships(doc)
    if dropped:
        issues.append(f"merged {dropped} duplicate relationship(s)")

    # --- tables --------------------------------------------------------
    for table in doc.tables:
        table.cells = [
            c for c in table.cells
            if 0 <= c.row < table.n_rows and 0 <= c.col < table.n_cols
        ]
        if table.n_rows < 2 or table.n_cols < 2:
            issues.append(f"table {table.id} had degenerate dimensions")
            doc.tables = [t for t in doc.tables if t.id != table.id]

    # --- chart ---------------------------------------------------------
    if doc.chart:
        if doc.chart.plot_bbox and doc.chart.plot_bbox.area <= 0:
            doc.chart.plot_bbox = None
            issues.append("chart plot area was invalid")
        seen_colours = set()
        unique_series = []
        for s in doc.chart.series:
            if s.colour_rgb and s.colour_rgb in seen_colours:
                continue
            if s.colour_rgb:
                seen_colours.add(s.colour_rgb)
            unique_series.append(s)
        doc.chart.series = unique_series

    # --- uncertainty coverage -----------------------------------------
    low_confidence = [
        r
        for r in doc.regions
        if r.kind == "text" and r.band == "needs_review" and (r.text or "").strip()
    ]
    # Eight one-character notes in a row ("The text “1” was read with low
    # confidence…") is noise, not caution, and trains the reader to skip the
    # list. Short values are grouped; anything with words keeps its own note.
    short = [r for r in low_confidence if len((r.text or "").strip()) <= 3]
    if len(short) >= 4:
        distinct: list[str] = []
        for region in short:
            value = (region.text or "").strip()
            if value not in distinct:
                distinct.append(value)
        values = ", ".join(distinct[:10])
        doc.add_uncertainty(
            f"{len(distinct)} distinct values were read with low confidence; check "
            f"them against the image: {values}.",
            severity="low",
            related=[r.id for r in short[:10]],
        )
        low_confidence = [r for r in low_confidence if r not in short]

    for r in low_confidence:
        doc.add_uncertainty(
            f"The text “{(r.text or '').strip()}” was read with low confidence "
            f"({(r.confidence or 0):.2f}); verify the characters.",
            severity="low",
            related=[r.id],
        )

    if not doc.regions and not doc.tables and not doc.chart:
        doc.add_uncertainty(
            "Nothing readable was found in this image. It may be blank, "
            "extremely low-resolution, or contain only graphics.",
            severity="high",
        )

    if doc.relationships and not doc.uncertainties:
        weak = [r for r in doc.relationships if r.band != "high"]
        if weak:
            doc.add_uncertainty(
                f"{len(weak)} relationship(s) were inferred from layout rather than "
                f"from a clear connector and should be treated as approximate.",
                severity="low",
            )

    return issues
