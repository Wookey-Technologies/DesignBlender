# SPDX-License-Identifier: Apache-2.0
"""The garment document: the single source of truth for one garment.

Conventions
- Meters, kilograms, seconds, radians.
- Pattern points are in the piece's own 2D frame. Where a piece sits on the
  pattern table is `Piece.layout`, so moving it there changes nothing else.
- IDs are strings such as "edge-12". They are unique within a garment, never
  reused, and are the only way objects refer to each other.
- Positions along an edge are fractions of its arc length, from 0 at its start
  to 1 at its end.
- The pattern view shows the front of the cloth. An outline may wind either way
  (mirrored pieces wind opposite ways); never infer the front from it.
- Derived data (sampled curves, meshes, simulated shapes) is never stored here.

`validate` checks structure and every stored size. For a single drawn pattern,
geometric problems are reported by the code that needs the geometry.
"""

from __future__ import annotations

import json
import math
import re
import types
import typing
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Literal, Optional

SCHEMA_VERSION = 23
MAX_PRESSURE = 100000.0  # Pa, about one atmosphere of pressure difference
MAX_STITCH_ROWS = 16
SYMMETRY_TOLERANCE = 1e-6  # m, between a point of a symmetric piece and its image

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]  # w, x, y, z

PieceState = Literal["active", "frozen", "off"]
FoldDirection = Literal["mountain", "valley"]  # seen from the front of the cloth
AttachmentRegion = Literal["neck", "shoulders", "chest", "waist", "hips", "wrists", "ankles", "other"]
ATTACHMENT_REGIONS = typing.get_args(AttachmentRegion)

_ID = re.compile(r"[a-z]+-([1-9][0-9]*)")


class DocumentError(ValueError):
    """The document is malformed. `problems` lists every reason found."""

    def __init__(self, problems):
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__("; ".join(self.problems))


@dataclass(frozen=True)
class Pucker:
    """Surface relief. Width is in meters on each side, density in folds per meter."""

    width: float = 0.018
    strength: float = 0.5
    density: float = 85.0
    variation: float = 0.8


@dataclass
class Edge:
    """A straight edge, or a cubic Bezier when both handles are set.

    Handles are offsets from their own end point, so they follow it when it
    moves. The control points are start, start + start_handle,
    end + end_handle, end.
    """

    id: str
    start: str  # point ID
    end: str  # point ID
    start_handle: Optional[Vec2] = None
    end_handle: Optional[Vec2] = None
    seam_allowance: Optional[float] = None  # None: use the piece; 0: no allowance
    pucker: Optional[Pucker] = None


@dataclass
class Notch:
    id: str
    edge: str
    position: float


@dataclass
class Fold:
    """A crease. An angle of 0 is flat; pi is folded flat onto itself."""

    angle: float = 0.0
    direction: FoldDirection = "mountain"


@dataclass
class InternalLine:
    """A connected run of edges inside a piece.

    An end that uses one of the outline's points is attached to the outline
    and moves with it.
    """

    id: str
    edges: list[Edge]
    closed: bool = False
    hole: bool = False  # remove the cloth inside; needs closed
    fold: Fold = field(default_factory=Fold)


@dataclass
class Layout:
    """Where a piece sits on the 2D pattern table. Display only.

    Rotates counterclockwise about the piece's local origin, then moves.
    """

    position: Vec2 = (0.0, 0.0)
    rotation: float = 0.0


@dataclass
class Guide:
    """A cylinder or cone around a body part, used to place pieces.

    Its axis is local +Z, starting at `location`. Angle 0 is local +X.
    """

    id: str
    name: str
    location: Vec3
    rotation: Quat
    length: float
    start_radius: float
    end_radius: float


@dataclass
class Placement:
    """Where a piece starts in 3D, before any simulation.

    With a guide, the piece's local origin goes to `around` and `height` on the
    guide, and the piece is bent by `wrap` (0 flat, 1 follows the guide). The
    front faces away from the guide. At `tilt` 0, local +Y runs along the
    guide's axis and local +X toward increasing `around`, which is
    counterclockwise about the axis. `tilt` turns the piece about its local
    origin, counterclockwise seen from the front.

    Without a guide, the piece lies in the garment's XY plane with its front
    toward +Z, and the guide fields are ignored. The Blender adapter reads
    this frame relative to the garment Empty; guides always use world space.

    The result is then rotated by `rotation` about the piece's local origin and
    moved by `location`, in world axes for a guide or garment axes otherwise.
    """

    guide: Optional[str] = None
    around: float = 0.0
    height: float = 0.0
    tilt: float = 0.0
    wrap: float = 1.0
    location: Vec3 = (0.0, 0.0, 0.0)
    rotation: Quat = (1.0, 0.0, 0.0, 0.0)


@dataclass
class Graphic:
    """An image rectangle seen from the front, independent of the grain."""

    id: str
    name: str
    image: Optional[str]
    position: Vec2
    rotation: float
    width: float
    height: float
    visible: bool = True


@dataclass
class Hardware:
    """A rigid mesh, mounted in local XY with its front toward +Z."""

    id: str
    name: str
    mesh: str  # key into mesh datablock links on the garment root
    position: Vec2
    rotation: float = 0.0
    scale: Vec3 = (1.0, 1.0, 1.0)
    side: Literal['front', 'back'] = 'front'
    lift: float = 0.0
    weight: float = 0.0  # grams; zero leaves the cloth unweighted


@dataclass
class Button:
    id: str
    position: Vec2
    diameter: float = 0.015
    color: Vec3 = (0.8, 0.8, 0.8)
    hole: Optional[str] = None
    fastened: bool = False


@dataclass
class Buttonhole:
    id: str
    position: Vec2
    rotation: float = 0.0
    length: float = 0.017
    color: Vec3 = (0.65, 0.5, 0.3)


@dataclass
class PinArea:
    """Closed rings in the flat pattern, with the original outline landmarks."""

    loops: list[list[Vec2]]
    frame: dict[str, Vec2]


@dataclass
class Pin:
    """Hold a spot, a whole edge or line by ID, or an area of the pattern.

    Radius and target are in meters. A missing target uses the cloth's position
    when simulation starts. Targets are relative to the garment Empty; body
    pins use them only as a starting point.
    """

    id: str
    position: Optional[Vec2]
    radius: float = 0.01
    hold: Literal["space", "body"] = "space"
    target: Optional[Vec3] = None
    enabled: bool = True
    path: Optional[str] = None
    area: Optional[PinArea] = None


@dataclass
class TackPoint:
    """One end of a tack, in the piece's flat frame."""

    id: str
    position: Vec2


@dataclass
class BodyPoint:
    """A place on the body, found again in any pose of the same mesh.

    `mesh` is a fingerprint of the body's faces; vertices and weights give the
    place on it. Position is the same place relative to the garment Empty when
    it was picked. It finds the nearest place on a different body.
    """

    mesh: str
    vertices: tuple[int, int, int]
    weights: Vec3
    position: Vec3


@dataclass
class Tack:
    """A thread holding tack point `a` to tack point `b`, or to the body.

    Length is the thread left between them in meters; zero holds them touching.
    Side is the side of the cloth they meet on when cloth folds to get there.
    """

    id: str
    a: str  # tack point ID
    b: Optional[str] = None  # tack point ID; None: held to `body`
    body: Optional[BodyPoint] = None
    length: float = 0.0
    side: Literal['front', 'back'] = 'front'


@dataclass
class Interfacing:
    stretch: float = 2.0
    bending: float = 10.0


@dataclass
class Steam:
    """Sparse node percentages in an affine flat frame, shared by all sizes."""

    cell: float = 0.01
    origin: Vec2 = (0.0, 0.0)
    axes: tuple[Vec2, Vec2] = ((1.0, 0.0), (0.0, 1.0))
    values: dict[str, float] = field(default_factory=dict)


@dataclass
class Piece:
    id: str
    name: str
    points: dict[str, Vec2]  # shared by outline and internal lines; order means nothing
    outline: list[Edge]  # closed loop, each edge starting where the last ended
    lines: list[InternalLine] = field(default_factory=list)
    notches: list[Notch] = field(default_factory=list)
    grain: float = 0.0  # warp direction, counterclockwise from local +Y
    fabric: Optional[str] = None  # None: Garment.default_fabric
    particle_distance: Optional[float] = None  # None: Garment.particle_distance
    state: PieceState = "active"
    layout: Layout = field(default_factory=Layout)
    placement: Optional[Placement] = None  # None: not placed in 3D yet
    # None, or the piece is edited symmetrically about its own Y axis (x = 0).
    # Maps every point, edge, line and notch to its mirror image in the piece,
    # or to itself on the axis. An edge runs opposite to its image, so a position
    # f on it is 1 - f there, except an internal edge along the axis.
    symmetry: Optional[dict[str, str]] = None
    graphics: list[Graphic] = field(default_factory=list)
    hardware: list[Hardware] = field(default_factory=list)
    buttons: list[Button] = field(default_factory=list)
    buttonholes: list[Buttonhole] = field(default_factory=list)
    seam_allowance: float = 0.0  # m, outside the sew outline; never part of the cloth mesh
    pins: list[Pin] = field(default_factory=list)
    shrink_warp: float = 0.0  # percent; negative stretches the rest cloth
    shrink_weft: float = 0.0
    interfacing: Optional[Interfacing] = None
    layer: int = 0
    pressure: float = 0.0  # Pa toward the front; negative toward the back
    steam: Optional[Steam] = None
    tack_points: list[TackPoint] = field(default_factory=list)
    print_x: float = 0.0  # repeat origin in local meters
    print_y: float = 0.0
    print_angle: float = 0.0  # counterclockwise from the grain


@dataclass
class Span:
    """Part of an edge, walked from `start` to `end`. start > end is reversed."""

    edge: str
    start: float = 0.0
    end: float = 1.0


@dataclass
class Elastic:
    """Tension along spans. Strength is N at the original pattern length."""

    id: str
    spans: list[Span]
    relaxed: float = 80.0  # percent of pattern length
    strength: float = 5.0


@dataclass
class Zipper:
    """Hardware dimensions in meters and linear RGB; closed walks from the seam start."""

    closed: float = 1.0
    width: float = 0.005
    color: Vec3 = (0.35, 0.35, 0.35)


@dataclass
class Seam:
    """Sews side `a` to side `b`, both walked from matching ends.

    Each side is one or more spans in order, so partial-edge and many-to-many
    seams need nothing extra. Points match at equal fractions of each side's
    total length, which spreads any difference evenly as ease.
    """

    id: str
    a: list[Span]
    b: list[Span]
    enabled: bool = True
    fold: Fold = field(default_factory=Fold)
    zipper: Optional[Zipper] = None
    pucker: Optional[Pucker] = None


@dataclass
class Attachment:
    """A line held on the body.

    Width is meters into the cloth on either side of the line, measured in
    the flat pattern within the piece owning each span, never across a seam.
    Stiffness is N/m^3: force per meter of displacement per square meter of
    cloth. None lets the solver choose.
    """

    id: str
    region: AttachmentRegion
    spans: list[Span]
    width: float = 0.03
    stiffness: Optional[float] = None
    enabled: bool = True


@dataclass
class Stitch:
    """Topstitching on flat cloth, with all lengths in meters.

    Outline offsets go into the cloth regardless of winding. Internal offsets
    are signed: positive is left of the edge's own direction. Further rows go
    away from the edge on the same side (left when offset is zero).
    """

    id: str
    name: str
    spans: list[Span]
    offset: float = 0.006
    rows: int = 1
    spacing: float = 0.003
    length: float = 0.003
    gap: float = 0.001
    thickness: float = 0.0005
    color: Vec3 = (0.65, 0.5, 0.3)


@dataclass
class Trim:
    """A cord diameter or binding coverage on each face, in meters.

    Fabric None uses the owning piece's fabric. Trims decorate the cloth;
    they add no solver particles or constraints.
    """

    id: str
    name: str
    spans: list[Span]
    kind: Literal['piping', 'binding'] = 'piping'
    width: float = 0.004
    color: Vec3 = (0.65, 0.5, 0.3)
    fabric: Optional[str] = None


@dataclass
class Pair:
    """Two pieces that are mirror images of each other.

    `match` maps the IDs of `a`'s points, edges, lines and notches to those of
    `b`. It is required while `shape` is linked. Matched edges run between
    matched points in the same direction, so a position along one means the same
    place on the other.
    """

    id: str
    a: str
    b: str
    shape: bool = True  # pattern edits are mirrored
    placement: bool = True  # 3D placement is mirrored
    match: dict[str, str] = field(default_factory=dict)


@dataclass
class Fabric:
    """Physical cloth properties. Backends and exporters convert these."""

    id: str
    name: str
    density: float = 0.15  # kg/m^2
    stretch_warp: float = 3000.0  # N/m
    stretch_weft: float = 3000.0  # N/m
    shear: float = 25.0  # N/m
    bend_warp: float = 6e-6  # N m
    bend_weft: float = 6e-6  # N m
    friction: float = 0.3
    thickness: float = 0.0006  # m
    color: Vec3 = (0.8, 0.8, 0.8)  # linear RGB
    buckling: float = 0.0  # 0 keeps round bends, 1 gives the sharpest creases
    legacy_bend: Optional[Vec2] = None  # original pair for interfacing and saved band frames

    def use_mean_bend(self):
        """Keep the original inputs when using the old solver's round folds."""
        self.buckling = 0.0
        if self.bend_warp != self.bend_weft:
            self.legacy_bend = (self.bend_warp, self.bend_weft)
            self.bend_warp = self.bend_weft = sum(self.legacy_bend) / 2

    def original_bend(self):
        """A script may change the bends without clearing the old pair."""
        if (self.legacy_bend and not self.buckling
                and self.bend_warp == self.bend_weft == sum(self.legacy_bend) / 2):
            return self.legacy_bend
        return None

    def scaled_bend(self, factor):
        """Warp and weft after applying interfacing."""
        # Older solvers multiplied before averaging. Rounding the other way
        # can change whether a tight seam closes.
        if pair := self.original_bend():
            warp, weft = pair
            mean = (warp * factor + weft * factor) / 2
            return mean, mean
        return self.bend_warp * factor, self.bend_weft * factor


@dataclass
class SizeGeometry:
    """Geometry in the base frame. IDs are shared by all sizes."""

    points: dict[str, Vec2] = field(default_factory=dict)
    handles: dict[str, tuple[Vec2, Vec2]] = field(default_factory=dict)
    positions: dict[str, Vec2] = field(default_factory=dict)
    notches: dict[str, float] = field(default_factory=dict)
    spans: dict[str, list[Span]] = field(default_factory=dict)


@dataclass
class Size:
    name: str = "Base"
    changes: SizeGeometry = field(default_factory=SizeGeometry)


@dataclass
class GraphicLook:
    image: Optional[str] = None
    visible: bool = True


@dataclass
class Colorway:
    # The initial ID is reserved, so old documents migrate deterministically.
    id: str = 'colorway-base'
    name: str = 'Base'
    colors: dict[str, Vec3] = field(default_factory=dict)
    graphics: dict[str, GraphicLook] = field(default_factory=dict)


@dataclass
class Garment:
    name: str
    default_fabric: str
    fabrics: list[Fabric]
    pieces: list[Piece] = field(default_factory=list)
    seams: list[Seam] = field(default_factory=list)
    pairs: list[Pair] = field(default_factory=list)
    guides: list[Guide] = field(default_factory=list)
    particle_distance: float = 0.01  # m
    next_id: int = 1
    attachments: list[Attachment] = field(default_factory=list)
    stitches: list[Stitch] = field(default_factory=list)
    elastics: list[Elastic] = field(default_factory=list)
    trims: list[Trim] = field(default_factory=list)
    sizes: list[Size] = field(default_factory=lambda: [Size()])
    base_size: str = "Base"
    current_size: str = "Base"
    size_base: Optional[SizeGeometry] = None
    colorways: list[Colorway] = field(default_factory=lambda: [Colorway()])
    current_colorway: str = 'colorway-base'
    tacks: list[Tack] = field(default_factory=list)

    def new_id(self, kind: str) -> str:
        """Return an unused ID such as "edge-12"."""
        result = f"{kind}-{self.next_id}"
        self.next_id += 1
        return result

    def piece(self, piece_id: str) -> Piece:
        for piece in self.pieces:
            if piece.id == piece_id:
                return piece
        raise KeyError(piece_id)

    def edge_owners(self) -> dict[str, tuple[Piece, Edge]]:
        """Map every outline and internal edge ID to its piece and edge."""
        return {edge.id: (piece, edge) for piece in self.pieces for edge in piece_edges(piece)}


def new_garment(name: str) -> Garment:
    garment = Garment(name=name, default_fabric="", fabrics=[])
    fabric = Fabric(id=garment.new_id("fabric"), name="Default")
    garment.fabrics.append(fabric)
    garment.default_fabric = fabric.id
    return garment


def piece_edges(piece: Piece):
    """Yield the outline edges, then each internal line's edges."""
    yield from piece.outline
    for line in piece.lines:
        yield from line.edges


# --- Validation ---------------------------------------------------------------


def validate(garment: Garment, *, size_geometry=True) -> None:
    """Raise DocumentError listing every structural problem."""
    problems: list[str] = []
    say = problems.append
    _check_numbers(garment, "garment", say)

    owner: dict[str, str] = {}  # ID -> what uses it

    def claim(item_id, what):
        match = _ID.fullmatch(item_id)
        if not match:
            say(f"{what} has a malformed ID {item_id!r}")
        elif int(match[1]) >= garment.next_id:
            say(f"{item_id} is not below next_id {garment.next_id}")
        if item_id in owner:
            say(f"{item_id} is used by both {owner[item_id]} and {what}")
        owner[item_id] = what

    for fabric in garment.fabrics:
        claim(fabric.id, "a fabric")
        if fabric.legacy_bend and min(fabric.legacy_bend) < 0:
            say(f"{fabric.id} legacy bending must not be negative")
        if not _finite(fabric.buckling) or not 0 <= fabric.buckling <= 1:
            say(f"{fabric.id} buckling must be between 0 and 1")
        for name in ("density", "stretch_warp", "stretch_weft", "shear", "thickness"):
            if not getattr(fabric, name) > 0:
                say(f"{fabric.id} {name} must be positive")
        for name in ("bend_warp", "bend_weft", "friction"):
            if getattr(fabric, name) < 0:
                say(f"{fabric.id} {name} must not be negative")
    for guide in garment.guides:
        claim(guide.id, "a guide")
        if not (guide.length > 0 and guide.start_radius > 0 and guide.end_radius > 0):
            say(f"{guide.id} length and radii must be positive")
        _check_rotation(guide.rotation, guide.id, say)

    fabrics = {f.id for f in garment.fabrics}
    guides = {g.id for g in garment.guides}
    if garment.default_fabric not in fabrics:
        say(f"default fabric {garment.default_fabric!r} does not exist")
    if not garment.particle_distance > 0:
        say("particle_distance must be positive")

    from . import tacks
    for piece in garment.pieces:
        claim(piece.id, "a piece")
        for problem in piece_treatment_problems(piece):
            say(f"{piece.id} {problem}")
        from . import steam
        for problem in steam.problems(piece.steam):
            say(f'{piece.id} {problem}')
        _check_allowance(piece.seam_allowance, piece.id, say)
        for point_id in piece.points:
            claim(point_id, f"a point of {piece.id}")
        for edge in piece_edges(piece):
            claim(edge.id, f"an edge of {piece.id}")
            _check_pucker(edge.pucker, edge.id, say)
            if edge.seam_allowance is not None:
                _check_allowance(edge.seam_allowance, edge.id, say)
            if (edge.start_handle is None) != (edge.end_handle is None):
                say(f"{edge.id} must have both handles or neither")
            for point_id in (edge.start, edge.end):
                if point_id not in piece.points:
                    say(f"{edge.id} uses {point_id}, which is not a point of {piece.id}")
        used = {p for e in piece_edges(piece) for p in (e.start, e.end)}
        for point_id in piece.points:
            if point_id not in used:
                say(f"{point_id} of {piece.id} is not used by any edge")

        _check_path(piece.outline, True, f"{piece.id} outline", say)
        for line in piece.lines:
            claim(line.id, f"an internal line of {piece.id}")
            _check_path(line.edges, line.closed, line.id, say)
            for edge in line.edges:
                if edge.seam_allowance is not None:
                    say(f"{edge.id} seam allowance is only allowed on outline edges")
            if line.hole and not line.closed:
                say(f"{line.id} is a hole but is not closed")
            _check_fold(line.fold, line.id, say)

        edge_ids = {e.id for e in piece_edges(piece)}
        for notch in piece.notches:
            claim(notch.id, f"a notch of {piece.id}")
            if notch.edge not in edge_ids:
                say(f"{notch.id} is on {notch.edge}, which is not an edge of {piece.id}")
            if not 0 <= notch.position <= 1:
                say(f"{notch.id} position must be from 0 to 1")
        for graphic in piece.graphics:
            claim(graphic.id, f"a graphic of {piece.id}")
            if not graphic.id.startswith("graphic-"):
                say(f"{graphic.id} must be a graphic ID")
            if type(graphic.visible) is not bool:
                say(f"{graphic.id} visibility must be true or false")
            if graphic.width <= 0 or graphic.height <= 0:
                say(f"{graphic.id} width and height must be positive")
            if graphic.image is not None and (not isinstance(graphic.image, str)
                    or not re.fullmatch(r"image-[1-9][0-9]*", graphic.image)):
                say(f"{graphic.id} image must be an image key")
        for collection, label, size in ((piece.buttons, 'button', 'diameter'),
                                        (piece.buttonholes, 'buttonhole', 'length')):
            for item in collection:
                claim(item.id, f'a {label} of {piece.id}')
                if not item.id.startswith(label + '-'):
                    say(f'{item.id} must be a {label} ID')
                value = getattr(item, size)
                if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                    say(f'{item.id} {size} must be positive and finite')
                if (not isinstance(item.color, (list, tuple)) or len(item.color) != 3
                        or any(type(c) not in (float, int) or not math.isfinite(c) or not 0 <= c <= 1 for c in item.color)):
                    say(f'{item.id} color must be linear RGB from 0 to 1')
                if isinstance(item, Buttonhole) and (type(item.rotation) not in (float, int) or not math.isfinite(item.rotation)):
                    say(f'{item.id} rotation must be finite')
                from . import buttons
                if (not isinstance(item.position, (list, tuple)) or len(item.position) != 2
                        or any(type(v) not in (float, int) or not math.isfinite(v) for v in item.position)):
                    say(f'{item.id} position must be a finite 2D point')
                elif not buttons.on_cloth(piece, item.position):
                    say(f'{item.id} must lie inside its piece and outside its holes')
        from . import hardware
        for item in piece.hardware:
            claim(item.id, f'hardware on {piece.id}')
            if not item.id.startswith('hardware-'):
                say(f'{item.id} must be a hardware ID')
            for problem in hardware.problems(piece, item):
                say(f'{item.id}: {problem}')
        for pin in piece.pins:
            claim(pin.id, f'a pin of {piece.id}')
            if not pin.id.startswith('pin-'):
                say(f'{pin.id} must be a pin ID')
            from . import pins
            for problem in pins.problems(piece, pin):
                say(f'{pin.id} {problem}')
        for point in piece.tack_points:
            claim(point.id, f'a tack point of {piece.id}')
            for problem in tacks.point_problems(piece, point):
                say(f'{point.id} {problem}')
        if piece.symmetry is not None:
            _check_symmetry(piece, say)
        if piece.fabric is not None and piece.fabric not in fabrics:
            say(f"{piece.id} uses missing fabric {piece.fabric}")
        if piece.particle_distance is not None and not piece.particle_distance > 0:
            say(f"{piece.id} particle_distance must be positive")
        if piece.placement is not None:
            if piece.placement.guide is not None and piece.placement.guide not in guides:
                say(f"{piece.id} is placed on missing guide {piece.placement.guide}")
            if not 0 <= piece.placement.wrap <= 1:
                say(f"{piece.id} wrap must be from 0 to 1")
            _check_rotation(piece.placement.rotation, f"{piece.id} placement", say)

    holes = {h.id: (p, h) for p in garment.pieces for h in p.buttonholes}
    occupied = set()
    for piece in garment.pieces:
        for button in piece.buttons:
            if type(button.fastened) is not bool:
                say(f'{button.id} fastened must be on or off')
            if button.hole is not None and not isinstance(button.hole, str):
                say(f'{button.id} hole must be a buttonhole ID or none')
                continue
            if button.hole is not None and button.hole not in holes:
                say(f'{button.id} uses missing buttonhole {button.hole}')
            if button.fastened:
                if button.hole is None:
                    say(f'{button.id} needs a buttonhole to fasten')
                elif button.hole in holes and holes[button.hole][0].state == 'off':
                    say(f'{button.id} cannot fasten to a piece that is off')
                if button.hole in occupied:
                    say(f'{button.hole} holds more than one fastened button')
                occupied.add(button.hole)

    edges = garment.edge_owners()
    for seam in garment.seams:
        claim(seam.id, "a seam")
        _check_fold(seam.fold, seam.id, say)
        _check_pucker(seam.pucker, seam.id, say)
        if seam.zipper is not None:
            for problem in zipper_problems(seam.zipper):
                say(f"{seam.id} {problem}")
        for side, spans in (("a", seam.a), ("b", seam.b)):
            if not spans:
                say(f"{seam.id} side {side} is empty")
            for span in spans:
                if span.edge not in edges:
                    say(f"{seam.id} side {side} uses missing edge {span.edge}")
                if not (0 <= span.start <= 1 and 0 <= span.end <= 1):
                    say(f"{seam.id} side {side} must stay within 0 to 1 of {span.edge}")
                if span.start == span.end:
                    say(f"{seam.id} side {side} has no length on {span.edge}")

    for elastic in garment.elastics:
        claim(elastic.id, "elastic")
        if not elastic.id.startswith('elastic-'):
            say(f'{elastic.id} must be an elastic ID')
        for problem in elastic_problems(elastic):
            say(f'{elastic.id} {problem}')
        if not elastic.spans:
            say(f'{elastic.id} needs an edge or internal line')
        for span in elastic.spans:
            if span.edge not in edges:
                say(f'{elastic.id} uses missing edge {span.edge}')
            if not (0 <= span.start <= 1 and 0 <= span.end <= 1) or span.start == span.end:
                say(f'{elastic.id} must cover a length within 0 to 1 of {span.edge}')

    for attachment in garment.attachments:
        claim(attachment.id, "an attachment")
        if attachment.region not in ATTACHMENT_REGIONS:
            say(f"{attachment.id} region must be one of {', '.join(ATTACHMENT_REGIONS)}")
        if not attachment.width > 0:
            say(f"{attachment.id} width must be positive")
        if attachment.stiffness is not None and not attachment.stiffness > 0:
            say(f"{attachment.id} stiffness must be positive")
        if not attachment.spans:
            say(f"{attachment.id} spans are empty")
        for span in attachment.spans:
            if span.edge not in edges:
                say(f"{attachment.id} uses missing edge {span.edge}")
            if not (0 <= span.start <= 1 and 0 <= span.end <= 1):
                say(f"{attachment.id} must stay within 0 to 1 of {span.edge}")
            if span.start == span.end:
                say(f"{attachment.id} has no length on {span.edge}")

    outline_ids = {e.id for p in garment.pieces for e in p.outline}
    for stitch in garment.stitches:
        claim(stitch.id, "topstitching")
        if not stitch.id.startswith("stitch-"):
            say(f"{stitch.id} must be a stitch ID")
        if not isinstance(stitch.name, str):
            say(f"{stitch.id} name must be text")
        if type(stitch.rows) is not int or not 1 <= stitch.rows <= MAX_STITCH_ROWS:
            say(f"{stitch.id} rows must be from 1 to {MAX_STITCH_ROWS}")
        for name in ("spacing", "length", "gap", "thickness"):
            value = getattr(stitch, name)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not value > 0:
                say(f"{stitch.id} {name} must be positive")
        if (not isinstance(stitch.color, (list, tuple)) or len(stitch.color) != 3
                or any(type(c) not in (int, float) or not 0 <= c <= 1 for c in stitch.color)):
            say(f"{stitch.id} color must be linear RGB from 0 to 1")
        if isinstance(stitch.offset, bool) or not isinstance(stitch.offset, (float, int)):
            say(f"{stitch.id} offset must be finite")
        elif stitch.offset < 0 and any(s.edge in outline_ids for s in stitch.spans):
            say(f"{stitch.id} outline offset must not be negative")
        if not stitch.spans:
            say(f"{stitch.id} spans are empty")
        for span in stitch.spans:
            if span.edge not in edges:
                say(f"{stitch.id} uses missing edge {span.edge}")
            if not (0 <= span.start <= 1 and 0 <= span.end <= 1):
                say(f"{stitch.id} must stay within 0 to 1 of {span.edge}")
            if span.start == span.end:
                say(f"{stitch.id} has no length on {span.edge}")

    for tack in garment.tacks:
        claim(tack.id, 'a tack')
        for problem in tacks.problems(tack):
            say(f'{tack.id} {problem}')
    for problem in tacks.link_problems(garment):
        say(problem)

    from . import trims
    for trim in garment.trims:
        claim(trim.id, 'piping or binding')
        if not trim.id.startswith('trim-'):
            say(f'{trim.id} must be a trim ID')
        for problem in trims.problems(garment, trim):
            say(f'{trim.id} {problem}')

    pieces = {p.id: p for p in garment.pieces}
    paired: set[str] = set()
    for pair in garment.pairs:
        claim(pair.id, "a pair")
        if pair.a == pair.b:
            say(f"{pair.id} pairs {pair.a} with itself")
        for piece_id in {pair.a, pair.b}:
            if piece_id not in pieces:
                say(f"{pair.id} uses missing piece {piece_id}")
            if piece_id in paired:
                say(f"{piece_id} is in more than one pair")
            paired.add(piece_id)
        if pair.shape and pair.a in pieces and pair.b in pieces:
            _check_match(pair, pieces[pair.a], pieces[pair.b], say)
            if pieces[pair.a].symmetry is not None or pieces[pair.b].symmetry is not None:
                say(f"{pair.id} shape-linked pieces must have symmetry None")

    if not problems:
        from . import colorways
        try:
            colorways.validate(garment)
        except DocumentError as error:
            problems.extend(error.problems)
    if not problems:
        from . import sizes
        try:
            if not sizes._preview.get():
                sizes.validate(garment, check_geometry=size_geometry)
        except DocumentError as error:
            problems.extend(error.problems)
    if problems:
        raise DocumentError(problems)


def _part_kinds(piece):
    return {
        "points": set(piece.points),
        "outline edges": {e.id for e in piece.outline},
        "internal edges": {e.id for line in piece.lines for e in line.edges},
        "internal lines": {line.id for line in piece.lines},
        "notches": {n.id for n in piece.notches},
        "buttons": {b.id for b in piece.buttons},
        "buttonholes": {h.id for h in piece.buttonholes},
        "hardware": {h.id for h in piece.hardware},
    }


def _check_symmetry(piece, say):
    ids = piece.symmetry
    kinds = _part_kinds(piece)
    if (set(ids) != set().union(*kinds.values())
            or any({ids.get(i) for i in parts} != parts for parts in kinds.values())
            or any(ids.get(b) != a for a, b in ids.items())):
        say(f"{piece.id} symmetry must match every part to its image and be an involution")
        return

    def mirrored(a, b):
        return abs(a[0] + b[0]) <= SYMMETRY_TOLERANCE and abs(a[1] - b[1]) <= SYMMETRY_TOLERANCE

    edges = {e.id: e for e in piece_edges(piece)}
    internal = kinds["internal edges"]
    for edge in edges.values():
        other = edges[ids[edge.id]]
        ends = ids.get(edge.start), ids.get(edge.end)
        axis = (edge.id in internal and edge.id == other.id
                and ends == (edge.start, edge.end))
        if not axis and ends != (other.end, other.start):
            say(f"{piece.id} symmetry edge ends do not match for {edge.id}")
            continue
        if edge.seam_allowance != other.seam_allowance:
            say(f"{piece.id} symmetry seam allowances do not match for {edge.id}")
        images = (other.start_handle, other.end_handle) if axis else (other.end_handle, other.start_handle)
        for handle, image in zip((edge.start_handle, edge.end_handle), images):
            if (handle is None) != (image is None) or (handle and not mirrored(handle, image)):
                say(f"{piece.id} symmetry curves do not mirror each other for {edge.id}")
    for point, where in piece.points.items():
        if not mirrored(where, piece.points[ids[point]]):
            say(f"{piece.id} symmetry points do not mirror each other for {point}")
    lines = {line.id: line for line in piece.lines}
    for line in piece.lines:
        other = lines[ids[line.id]]
        if ({ids[e.id] for e in line.edges} != {e.id for e in other.edges}
                or (line.closed, line.hole, line.fold) != (other.closed, other.hole, other.fold)):
            say(f"{piece.id} symmetry line edges or flags do not match for {line.id}")
    notches = {n.id: n for n in piece.notches}
    for notch in piece.notches:
        other, edge = notches[ids[notch.id]], edges.get(notch.edge)
        if edge is None or ids[edge.id] != other.edge:
            say(f"{piece.id} symmetry notch edges do not match for {notch.id}")
            continue
        along = edge.id == other.edge and ids.get(edge.start) == edge.start
        if abs(other.position - (notch.position if along else 1 - notch.position)) > SYMMETRY_TOLERANCE:
            say(f"{piece.id} symmetry notches do not mirror each other for {notch.id}")

    for collection in (piece.buttons, piece.buttonholes):
        parts = {item.id: item for item in collection}
        for item in collection:
            other = parts[ids[item.id]]
            if not mirrored(item.position, other.position) or item.color != other.color:
                say(f'{piece.id} symmetry parts do not mirror each other for {item.id}')
            if isinstance(item, Button):
                if item.diameter != other.diameter:
                    say(f'{piece.id} symmetry button sizes do not match for {item.id}')
            elif (item.length != other.length or
                  abs(math.remainder(item.rotation + other.rotation, math.pi)) > SYMMETRY_TOLERANCE):
                say(f'{piece.id} symmetry buttonholes do not mirror each other for {item.id}')

    from . import hardware
    parts = {item.id: item for item in piece.hardware}
    for item in piece.hardware:
        other = parts[ids[item.id]]
        if item is not other and not hardware.is_image(item, other):
            say(f'{piece.id} hardware does not mirror for {item.id}')
        elif item is other and abs(item.position[0]) > SYMMETRY_TOLERANCE:
            say(f'{piece.id} hardware must sit on the symmetry axis for {item.id}')


def _check_match(pair, a, b, say):
    match = pair.match
    a_parts, b_parts = _part_kinds(a), _part_kinds(b)
    complete = set(match) == set().union(*a_parts.values())
    for kind, ids in a_parts.items():
        targets = [match.get(i) for i in ids]
        if set(targets) != b_parts[kind] or len(targets) != len(b_parts[kind]):
            complete = False
    if not complete:
        say(f"{pair.id} does not match every part of {a.id} to one of the same kind in {b.id}")
        return

    if a.seam_allowance != b.seam_allowance:
        say(f"{pair.id} linked piece seam allowances do not match")
    b_edges = {e.id: e for e in piece_edges(b)}
    for edge in piece_edges(a):
        other = b_edges[match[edge.id]]
        if edge.seam_allowance != other.seam_allowance:
            say(f"{pair.id} linked edge seam allowances do not match for {edge.id}")
        if (match.get(edge.start), match.get(edge.end)) != (other.start, other.end):
            say(f"{pair.id} matches {edge.id} to {other.id}, but their end points do not match")
    b_lines = {line.id: line for line in b.lines}
    for line in a.lines:
        other = b_lines[match[line.id]]
        if {match[e.id] for e in line.edges} != {e.id for e in other.edges}:
            say(f"{pair.id} matches {line.id} to {other.id}, but their edges do not match")
    b_notches = {n.id: n for n in b.notches}
    for notch in a.notches:
        other = b_notches[match[notch.id]]
        if match.get(notch.edge) != other.edge:
            say(f"{pair.id} matches {notch.id} to {other.id}, but their edges do not match")


def _check_pucker(settings, where, say):
    if settings is None:
        return
    if not isinstance(settings, Pucker):
        say(f"{where} has invalid puckering settings")
        return
    for name in ("width", "density", "strength", "variation"):
        value = getattr(settings, name)
        unit = name in ("strength", "variation")
        if (type(value) not in (int, float) or not math.isfinite(value)
                or not (0 <= value <= 1 if unit else value > 0)):
            say(f"{where} puckering {name} must be " + ("from 0 to 1" if unit else "positive and finite"))


def _check_allowance(value, what, say):
    if (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
        say(f"{what} seam allowance must be a finite nonnegative number")


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def elastic_problems(elastic):
    if not _finite(elastic.relaxed) or not 0 < elastic.relaxed < 100:
        yield 'Relaxed length must be greater than 0 and less than 100%'
    if not _finite(elastic.strength) or elastic.strength <= 0:
        yield 'Strength must be positive and finite'


def piece_treatment_problems(piece):
    if type(piece.layer) is not int or not -1000 <= piece.layer <= 1000:
        yield 'Layer must be a whole number between -1000 and 1000'
    if not _finite(piece.pressure) or abs(piece.pressure) > MAX_PRESSURE:
        yield 'Pressure must be between -100000 and 100000 Pa'
    for name in ('shrink_warp', 'shrink_weft'):
        if not _finite(getattr(piece, name)) or getattr(piece, name) >= 100:
            yield f'{name} must be finite and less than 100%'
    if piece.interfacing is not None:
        if not isinstance(piece.interfacing, Interfacing):
            yield 'Interfacing must have stretch and bending multipliers'
            return
        for name in ('stretch', 'bending'):
            value = getattr(piece.interfacing, name)
            if not _finite(value) or value < 1:
                yield f'Interfacing {name} must be finite and at least 1'


def _check_path(edges, closed, what, say):
    if len(edges) < (2 if closed else 1):
        say(f"{what} has too few edges")
        return
    for edge, following in zip(edges, edges[1:] + edges[:1] if closed else edges[1:]):
        if edge.end != following.start:
            say(f"{what} is not connected between {edge.id} and {following.id}")
    starts = [e.start for e in edges]
    visited = starts if closed else starts + [edges[-1].end]
    if len(set(visited)) != len(visited):
        say(f"{what} visits a point twice")


def _check_fold(fold, what, say):
    if not 0 <= fold.angle <= math.pi:
        say(f"{what} fold angle must be from 0 to pi")


def zipper_problems(zipper):
    def finite(value):
        return type(value) in (int, float) and math.isfinite(value)
    if not finite(zipper.closed) or not 0 <= zipper.closed <= 1:
        yield "Closed must be from 0 to 1"
    if not finite(zipper.width) or zipper.width <= 0:
        yield "Width must be positive and finite"
    if (not isinstance(zipper.color, (list, tuple)) or len(zipper.color) != 3
            or any(not finite(c) or not 0 <= c <= 1 for c in zipper.color)):
        yield "Color must be linear RGB from 0 to 1"


def _check_rotation(rotation, what, say):
    if abs(math.hypot(*rotation) - 1) > 1e-4:
        say(f"{what} rotation must be a unit quaternion")


def _check_numbers(value, where, say):
    if isinstance(value, float):
        if not math.isfinite(value):
            say(f"{where} is not a finite number")
    elif is_dataclass(value):
        for f in fields(value):
            _check_numbers(getattr(value, f.name), f"{where}.{f.name}", say)
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_numbers(item, f"{where}[{key}]", say)
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _check_numbers(item, f"{where}[{i}]", say)


# --- JSON ---------------------------------------------------------------------


def dumps(garment: Garment) -> str:
    """Validate and serialize. Equal garments always give identical text."""
    from .sizes import _preview
    from . import colorways
    colorways.sync(garment)
    token = _preview.set(False)
    try:
        validate(garment)
    finally:
        _preview.reset(token)
    # Parsing our own output checks types and turns 0 and -0.0 into 0.0.
    garment = _parse(Garment, json.loads(json.dumps(asdict(garment))), "garment")
    data = {"schema_version": SCHEMA_VERSION, "garment": asdict(garment)}
    text = json.dumps(data, sort_keys=True, indent=1, ensure_ascii=False, allow_nan=False)
    return re.sub(r'"values": \{[^{}]*\}',
                  lambda match: '"values": ' + json.dumps(json.loads('{' + match[0] + '}')['values'],
                      sort_keys=True, separators=(',', ':')), text)


def loads(text: str) -> Garment:
    """Parse and validate. Raise DocumentError if the text is not a garment."""
    try:
        data = json.loads(text)
    except ValueError as error:
        raise DocumentError(f"not valid JSON: {error}") from error
    if not isinstance(data, dict) or "schema_version" not in data:
        raise DocumentError("not a DesignBlender garment")
    version = data["schema_version"]
    if type(version) is not int or not 1 <= version <= SCHEMA_VERSION:
        raise DocumentError(f"schema version {version} is not supported; expected {SCHEMA_VERSION}")
    if version == 1 and isinstance(data.get("garment"), dict):
        data["garment"].setdefault("attachments", [])
    if version in (1, 2) and isinstance(data.get("garment"), dict):
        pieces = data["garment"].get("pieces")
        if isinstance(pieces, list):
            for piece in pieces:
                if isinstance(piece, dict):
                    piece.setdefault("symmetry", None)
    if version in (1, 2, 3) and isinstance(data.get("garment"), dict):
        pieces = data["garment"].get("pieces")
        if isinstance(pieces, list):
            for piece in pieces:
                if isinstance(piece, dict):
                    piece.setdefault("graphics", [])
    if version < 5 and isinstance(data.get("garment"), dict):
        data["garment"].setdefault("stitches", [])
    if version < 6 and isinstance(data.get("garment"), dict):
        seams = data["garment"].get("seams")
        if isinstance(seams, list):
            for seam in seams:
                if isinstance(seam, dict):
                    seam.setdefault("zipper", None)
    if version < 7 and isinstance(data.get("garment"), dict):
        pieces = data["garment"].get("pieces")
        if isinstance(pieces, list):
            for piece in pieces:
                if isinstance(piece, dict):
                    piece.setdefault("buttons", [])
                    piece.setdefault("buttonholes", [])
    if version < 8 and isinstance(data.get("garment"), dict):
        pieces = data["garment"].get("pieces")
        for piece in pieces if isinstance(pieces, list) else []:
            if isinstance(piece, dict):
                piece.setdefault("seam_allowance", 0.0)
                paths = [piece.get("outline", [])]
                lines = piece.get("lines")
                if isinstance(lines, list):
                    paths += [line.get("edges") for line in lines if isinstance(line, dict)]
                for path in paths:
                    for edge in path if isinstance(path, list) else []:
                        if isinstance(edge, dict):
                            edge.setdefault("seam_allowance", None)
    if version < 9 and isinstance(data.get("garment"), dict):
        pieces = data["garment"].get("pieces")
        for piece in pieces if isinstance(pieces, list) else []:
            if isinstance(piece, dict):
                piece.setdefault("pins", [])
    if version < 10 and isinstance(data.get("garment"), dict):
        data['garment'].setdefault('elastics', [])
        pieces = data['garment'].get('pieces')
        for piece in pieces if isinstance(pieces, list) else []:
            if isinstance(piece, dict):
                piece.setdefault('shrink_warp', 0.0)
                piece.setdefault('shrink_weft', 0.0)
                piece.setdefault('interfacing', None)
    if version < 11 and isinstance(data.get('garment'), dict):
        pieces = data['garment'].get('pieces')
        for piece in pieces if isinstance(pieces, list) else []:
            if isinstance(piece, dict):
                piece.setdefault('layer', 0)
                piece.setdefault('pressure', 0.0)
    if version < 12 and isinstance(data.get('garment'), dict):
        data['garment'].setdefault('trims', [])
    if version < 13 and isinstance(data.get('garment'), dict):
        data['garment'].update(sizes=[asdict(Size())], base_size="Base",
                               current_size="Base", size_base=None)
    # Schema 14 was never released.
    if version < 15 and isinstance(data.get('garment'), dict):
        pieces = data['garment'].get('pieces')
        for piece in pieces if isinstance(pieces, list) else []:
            if isinstance(piece, dict):
                piece.setdefault('hardware', [])
    if version < 16 and isinstance(data.get('garment'), dict):
        data['garment'].update(colorways=[asdict(Colorway())], current_colorway='colorway-base')
        pieces = data['garment'].get('pieces')
        for piece in pieces if isinstance(pieces, list) else []:
            if not isinstance(piece, dict):
                continue
            graphics = piece.get('graphics')
            for graphic in graphics if isinstance(graphics, list) else []:
                if isinstance(graphic, dict):
                    graphic.setdefault('visible', True)
    # Weight does not depend on the colorways migration in schema 16.
    if version < 17 and isinstance(data.get('garment'), dict):
        pieces = data['garment'].get('pieces')
        for piece in pieces if isinstance(pieces, list) else []:
            if isinstance(piece, dict) and isinstance(piece.get('hardware'), list):
                for item in piece['hardware']:
                    if isinstance(item, dict):
                        item.setdefault('weight', 0.0)
    if version < 18 and isinstance(data.get('garment'), dict):
        pieces = data['garment'].get('pieces')
        for piece in pieces if isinstance(pieces, list) else []:
            if isinstance(piece, dict):
                piece.setdefault('steam', None)
    if version < 19 and isinstance(data.get('garment'), dict):
        data['garment'].setdefault('tacks', [])
        pieces = data['garment'].get('pieces')
        for piece in pieces if isinstance(pieces, list) else []:
            if isinstance(piece, dict):
                piece.setdefault('tack_points', [])
    if version < 20 and isinstance(data.get('garment'), dict):
        pieces = data['garment'].get('pieces')
        for piece in pieces if isinstance(pieces, list) else []:
            if isinstance(piece, dict):
                for field in ('print_x', 'print_y', 'print_angle'):
                    piece.setdefault(field, 0.0)
    if version < 21 and isinstance(data.get('garment'), dict):
        pieces = data['garment'].get('pieces')
        for piece in pieces if isinstance(pieces, list) else []:
            if isinstance(piece, dict) and isinstance(piece.get('pins'), list):
                for pin in piece['pins']:
                    if isinstance(pin, dict):
                        pin.setdefault('path', None)
                        pin.setdefault('area', None)
    if version < 22 and isinstance(data.get('garment'), dict):
        seams = data['garment'].get('seams')
        for seam in seams if isinstance(seams, list) else []:
            if isinstance(seam, dict):
                seam.setdefault('pucker', None)
        pieces = data['garment'].get('pieces')
        for piece in pieces if isinstance(pieces, list) else []:
            if not isinstance(piece, dict):
                continue
            lines = piece.get('lines')
            paths = [piece.get('outline')]
            if isinstance(lines, list):
                paths += [line.get('edges') for line in lines if isinstance(line, dict)]
            for path in paths:
                for edge in path if isinstance(path, list) else []:
                    if isinstance(edge, dict):
                        edge.setdefault('pucker', None)
    old_bends = []
    if version < 23 and isinstance(data.get('garment'), dict):
        fabrics = data['garment'].get('fabrics')
        for i, fabric in enumerate(fabrics if isinstance(fabrics, list) else []):
            if isinstance(fabric, dict):
                if 'buckling' not in fabric:
                    old_bends.append(i)
                    fabric['buckling'] = 0.0
                fabric.setdefault('legacy_bend', None)
    garment = _parse(Garment, data.get("garment"), "garment")
    if version < 16:
        from . import colorways
        colorways.sync(garment)
    # As for single-size files, allow damaged outlines to open for repair.
    validate(garment, size_geometry=False)
    # The old solver used the mean. Check both values before averaging.
    for i in old_bends:
        garment.fabrics[i].use_mean_bend()
    for fabric in garment.fabrics:
        fabric.legacy_bend = fabric.original_bend()
    return garment


def _parse(kind, value, where):
    """Build `kind` from JSON data, rejecting wrong types and unknown fields."""
    origin, args = typing.get_origin(kind), typing.get_args(kind)
    if origin in (typing.Union, types.UnionType):  # only Optional is used
        if value is None:
            return None
        return _parse(next(a for a in args if a is not type(None)), value, where)
    if origin is Literal:
        if value in args:
            return value
        raise DocumentError(f"{where} must be one of {', '.join(args)}")
    if is_dataclass(kind):
        if not isinstance(value, dict):
            raise DocumentError(f"{where} must be an object")
        hints = typing.get_type_hints(kind)
        wrong = sorted(set(value) ^ set(hints))
        if wrong:
            raise DocumentError(f"{where} has missing or unknown fields: {', '.join(wrong)}")
        return kind(**{k: _parse(t, value[k], f"{where}.{k}") for k, t in hints.items()})
    if origin is list and isinstance(value, list):
        return [_parse(args[0], v, f"{where}[{i}]") for i, v in enumerate(value)]
    if origin is tuple and isinstance(value, list) and len(value) == len(args):
        return tuple(_parse(t, v, f"{where}[{i}]") for i, (t, v) in enumerate(zip(args, value)))
    if origin is dict and isinstance(value, dict):
        return {k: _parse(args[1], v, f"{where}[{k}]") for k, v in value.items()}
    if kind is float and type(value) in (int, float):
        return float(value) + 0.0  # -0.0 becomes 0.0
    if kind in (str, int, bool) and type(value) is kind:
        return value
    raise DocumentError(f"{where} has the wrong type")
