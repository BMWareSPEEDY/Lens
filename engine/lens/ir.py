"""The Intermediate Representation (IR).

This module is the contract between the pipeline stages, the API, the exporter
and the UI. Everything else in the engine may change; this should not change
casually, and it is versioned.

Design rules taken from the product spec:
  * coordinates are normalised 0..1 so the IR is resolution independent
  * raw OCR text and interpreted text are separate fields valid
  * observed facts and inferred relationships are separate collections
  * every claim carries its own confidence and its evidence basis
  * nothing is dropped silently - unreadable items become uncertainties
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

IR_VERSION = "1.2"

RegionKind = Literal[
    "text",        # a text line or block recognised by OCR
    "ui_element",  # a button, dialog, field detected inside a screenshot
    "object",      # a distinct visual object (cell, chloroplast, blob)
    "shape",       # a geometric primitive (line, arrow, axis, bar)
    "table",       # a whole table region
    "table_cell",
    "chart",       # a whole chart region
    "axis",
    "legend",
    "legend_entry",
    "page",        # the page / image border
    "unknown",
]

RelationType = Literal[
    "contains",
    "inside",
    "adjacent_to",
    "points_to",
    "connected_to",
    "above",
    "below",
    "left_of",
    "right_of",
    "belongs_to",
    "labels",
    "part_of",
    "same_row",
    "same_column",
    "same_series",
    "fits_trend",
]

RelationStatus = Literal[
    "observed",   # geometry is unambiguous; safe to state plainly
    "candidate",  # plausible, must be reviewed
    "uncertain",  # weak evidence; state explicitly as unclear
]

EvidenceBasis = Literal[
    "geometry",   # deterministic box/line geometry
    "arrow",      # arrowhead traced to a target
    "alignment",  # row/column alignment
    "colour",     # colour match between legend and series
    "ocr",        # text content only
    "vlm",        # model suggestion
    "user",       # supplied by the user
]

ConfidenceBand = Literal["high", "medium", "needs_review"]


class BBox(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float

    @field_validator("x0", "y0", "x1", "y1")
    @classmethod
    def _unit_range(cls, v: float) -> float:
        return min(1.0, max(0.0, float(v)))

    @model_validator(mode="after")
    def _ordered(self) -> BBox:
        # An inverted box is a bug upstream, not a zero-size box: silently
        # keeping it would drop a real region without a trace.
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError(
                f"inverted bbox ({self.x0}, {self.y0}) -> ({self.x1}, {self.y1})"
            )
        return self

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    def iou(self, other: BBox) -> float:
        ix0, iy0 = max(self.x0, other.x0), max(self.y0, other.y0)
        ix1, iy1 = min(self.x1, other.x1), min(self.y1, other.y1)
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        union = self.area + other.area - inter
        return 0.0 if union <= 0 else inter / union

    def contains_point(self, x: float, y: float, pad: float = 0.0) -> bool:
        return (
            self.x0 - pad <= x <= self.x1 + pad
            and self.y0 - pad <= y <= self.y1 + pad
        )

    def distance_to_point(self, x: float, y: float) -> float:
        dx = max(self.x0 - x, 0.0, x - self.x1)
        dy = max(self.y0 - y, 0.0, y - self.y1)
        return (dx * dx + dy * dy) ** 0.5


def confidence_band(score: float | None, *, review_below: float = 0.65,
                    high_at: float = 0.90) -> ConfidenceBand:
    """Map a raw model score to a user-facing band.

    Deliberately conservative: model scores are not calibrated against each
    other, so a 0.65 threshold means "review this", not "this is right".
    """
    if score is None:
        return "needs_review"
    if score >= high_at:
        return "high"
    if score >= review_below:
        return "medium"
    return "needs_review"


class Region(BaseModel):
    id: str
    kind: RegionKind
    bbox: BBox
    text: str | None = None              # exact characters as read
    label: str | None = None             # interpretation of a non-text object
    confidence: float | None = None      # raw model/geometry score
    source: str = "ocr"                  # which stage produced it
    attributes: dict[str, Any] = Field(default_factory=dict)

    @property
    def band(self) -> ConfidenceBand:
        return confidence_band(self.confidence)

    def display(self) -> str:
        return (self.text or self.label or "").strip()


class Relationship(BaseModel):
    source: str
    relation: RelationType
    target: str
    confidence: float
    status: RelationStatus
    basis: EvidenceBasis
    note: str | None = None

    @property
    def band(self) -> ConfidenceBand:
        return confidence_band(self.confidence)


class Uncertainty(BaseModel):
    text: str
    severity: Literal["low", "medium", "high"] = "medium"
    related_ids: list[str] = Field(default_factory=list)


class TableCell(BaseModel):
    row: int
    col: int
    text: str
    confidence: float | None = None
    region_id: str | None = None


class Table(BaseModel):
    id: str
    bbox: BBox
    n_rows: int
    n_cols: int
    cells: list[TableCell] = Field(default_factory=list)
    header_row: bool = True
    confidence: float | None = None
    uncertainties: list[str] = Field(default_factory=list)

    def grid(self) -> list[list[str]]:
        out = [["" for _ in range(self.n_cols)] for _ in range(self.n_rows)]
        for c in self.cells:
            if 0 <= c.row < self.n_rows and 0 <= c.col < self.n_cols:
                out[c.row][c.col] = c.text
        return out

    def to_markdown(self) -> str:
        rows = self.grid()
        if not rows:
            return ""
        width = [max(3, *(len(r[c]) for r in rows)) for c in range(self.n_cols)]
        def fmt(row: list[str]) -> str:
            return "| " + " | ".join(cell.ljust(width[i]) for i, cell in enumerate(row)) + " |"
        lines = [fmt(rows[0]), "| " + " | ".join("-" * w for w in width) + " |"]
        lines += [fmt(r) for r in rows[1:]]
        return "\n".join(lines)


class ChartSeries(BaseModel):
    name: str
    evidence: str                       # how the name was linked, in plain words
    colour_rgb: tuple[int, int, int] | None = None
    trend: Literal["rising", "falling", "flat", "unclear", "unknown"] = "unknown"
    confidence: float | None = None


class AxisInfo(BaseModel):
    label: str | None = None
    ticks: list[str] = Field(default_factory=list)
    unit: str | None = None
    axis_bbox: BBox | None = None


class ChartInfo(BaseModel):
    chart_type: str = "unknown"         # line, bar, scatter, pie, unknown
    title: str | None = None
    x_axis: AxisInfo = Field(default_factory=AxisInfo)
    y_axis: AxisInfo = Field(default_factory=AxisInfo)
    series: list[ChartSeries] = Field(default_factory=list)
    plot_bbox: BBox | None = None
    confidence: float | None = None


class StageTiming(BaseModel):
    stage: str
    ms: float
    detail: str | None = None


class VisualObject(BaseModel):
    """A non-text object proposed by a vision model.

    Kept separate from `Region`: a region is something the pipeline measured,
    while this is a model's naming of it. The two are never merged silently.
    """

    id: str
    name: str
    position: str | None = None
    bbox: BBox | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    confidence: float | None = None
    source: str = "mirage"


class ReadingFormula(BaseModel):
    """A formula as a reading model understood it, in three complementary forms."""

    latex: str | None = None            # renderable form
    plain: str | None = None            # linear / spoken form for readers without LaTeX
    parts: str | None = None            # what each symbol means


class Reading(BaseModel):
    """A semantic reading of the page, written for a text-only reader.

    This is the layer that answers "what is this image actually saying". It is
    model-assisted and always labelled as such: it never replaces the OCR text
    or the measured geometry, it sits above them so a reader who cannot see the
    image can understand it before checking the evidence.
    """

    summary: str | None = None
    page_kind: str | None = None
    question_text: str | None = None
    formula: ReadingFormula | None = None
    figure: str | None = None
    options: list[str] = Field(default_factory=list)
    asks: str | None = None
    unclear: list[str] = Field(default_factory=list)
    model: str | None = None
    confidence: float | None = None

    def is_empty(self) -> bool:
        return not any(
            [
                self.summary,
                self.question_text,
                self.formula and (self.formula.latex or self.formula.plain),
                self.figure,
                self.options,
                self.asks,
            ]
        )


class SceneInfo(BaseModel):
    """A model-assisted description of the scene and its objects."""

    summary: str | None = None
    objects: list[VisualObject] = Field(default_factory=list)
    relations: list[str] = Field(default_factory=list)
    model: str | None = None
    confidence: float | None = None


class FigureMarker(BaseModel):
    """A small attached marker (circle, cross) on a drawn figure."""

    kind: Literal["circle", "cross", "unknown"] = "unknown"
    position: str                     # 8-way sector, relative to the figure
    angle_deg: float                  # 0 = right, 90 = down (image coordinates)
    bbox: BBox | None = None
    confidence: float | None = None


class FigureInfo(BaseModel):
    """A drawn figure with attached markers, e.g. a rotation puzzle panel."""

    id: str
    bbox: BBox
    shape: str | None = None          # "six-pointed star", when the model named it
    markers: list[FigureMarker] = Field(default_factory=list)
    point_count: int | None = None    # outer points, measured from the outline
    confidence: float | None = None
    source: str = "geometry"


class ImageMeta(BaseModel):
    filename: str | None = None
    format: str | None = None
    width: int
    height: int
    mode: str | None = None
    has_alpha: bool = False
    orientation_corrected: bool = False
    work_width: int | None = None
    work_height: int | None = None


class EngineInfo(BaseModel):
    name: str = "lens-engine"
    version: str
    ir_version: str = IR_VERSION
    ocr_backend: str
    vlm_used: bool = False
    vlm_model: str | None = None
    vision_model: str | None = None
    deterministic_only: bool = True


class Document(BaseModel):
    """The full analysis result for one image."""

    session_id: str
    created_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )
    image: ImageMeta
    image_types: list[str] = Field(default_factory=list)
    type_confidence: float | None = None
    type_reasons: dict[str, list[str]] = Field(default_factory=dict)
    features: dict[str, float] = Field(default_factory=dict)
    overview: str | None = None
    overview_source: Literal["deterministic", "vlm"] = "deterministic"
    regions: list[Region] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    tables: list[Table] = Field(default_factory=list)
    chart: ChartInfo | None = None
    scene: SceneInfo | None = None
    reading: Reading | None = None
    figures: list[FigureInfo] = Field(default_factory=list)
    uncertainties: list[Uncertainty] = Field(default_factory=list)
    timings: list[StageTiming] = Field(default_factory=list)
    engine: EngineInfo
    user_question: str | None = None
    warnings: list[str] = Field(default_factory=list)

    # ---- convenience ---------------------------------------------------
    def region(self, region_id: str) -> Region | None:
        return next((r for r in self.regions if r.id == region_id), None)

    def text_regions(self) -> list[Region]:
        return [r for r in self.regions if r.kind == "text" and r.text]

    def full_text(self) -> str:
        return "\n".join(r.text or "" for r in self.text_regions())

    def primary_type(self) -> str:
        return self.image_types[0] if self.image_types else "unknown"

    def add_uncertainty(self, text: str, *, severity: str = "medium",
                        related: list[str] | None = None) -> None:
        item = Uncertainty(
            text=text, severity=severity, related_ids=related or []  # type: ignore[arg-type]
        )
        if all(u.text != text for u in self.uncertainties):
            self.uncertainties.append(item)

    def timing(self, stage: str, ms: float, detail: str | None = None) -> None:
        self.timings.append(StageTiming(stage=stage, ms=round(ms, 1), detail=detail))

    def total_ms(self) -> float:
        return round(sum(t.ms for t in self.timings), 1)
