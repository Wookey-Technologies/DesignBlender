# SPDX-License-Identifier: Apache-2.0
"""Cloth simulation behind an interface that any solver can implement.

Must not import bpy. A backend is a module with:

    NAME            shown to the user
    unavailable()   why it cannot run here, or None if it can
    start(data, bodies, gravity, floor) -> Simulation
    settle_swatch(data)   equilibrium positions of a clamped sample

`start` may take seconds, and raises SolverError if the garment cannot be
simulated. Use `backend()` to get one; never import a backend directly.
"""

import importlib
import math
from dataclasses import dataclass, field, replace
from typing import Protocol

import numpy as np

from ..core import cloth_scale
from ..core.document import Fabric
from ..core.fabric_metric import rest_metric

_BACKENDS = ("sansar_clothfit",)  # best first


class SolverError(RuntimeError):
    """The solver cannot start or continue. The message says why."""


@dataclass
class Body:
    """A closed surface the cloth collides with, triangles facing outward."""

    positions: np.ndarray  # (n, 3)
    triangles: np.ndarray  # (m, 3)
    collision_order: np.ndarray | None = None  # stable face indices when the source enumerates faces arbitrarily


@dataclass(frozen=True)
class SeamInfo:
    """Pattern identity and intended separation of one solver seam run."""

    id: str
    name: str
    lengths: tuple[float, float]
    gap: float = 0.0
    display_id: str = ''

    @property
    def stop_prefix(self):
        return f'{self.name} ({self.display_id or self.id}): sewing stopped closing at '


@dataclass
class ClothInput:
    """Cloth and creases, independent of a particular solver.

    Fold angles are radians: 0 is flat, +pi folds mountain onto itself,
    -pi folds valley onto itself. A mountain ridge points toward the front
    (triangle normals); its sides bend toward the back. Vertex order does
    not change the sign. Unlisted edges and seams have no authored fold.
    """

    positions: np.ndarray  # (n, 3) starting shape, meters
    rest: np.ndarray  # (n, 2) pattern shape, with pieces spread well apart
    triangles: np.ndarray  # (m, 3) facing the front
    metric: np.ndarray  # (m, 3, 2) pattern shape per corner, along weft and warp
    locked: np.ndarray  # (n,) True where the cloth must not move
    seams: list  # (a, b) arrays of vertex pairs, each unbroken on both sides
    fabrics: list[Fabric]
    triangle_fabric: np.ndarray  # (m,) index into fabrics
    folds: dict = field(default_factory=dict)  # (vertex, vertex) -> signed angle
    seam_angles: list = field(default_factory=list)  # signed angle for each seam; empty means flat
    holds: list = field(default_factory=list)  # BodyHold springs, independent of hand dragging
    pins: list = field(default_factory=list)  # PinHold patches
    buttons: list = field(default_factory=list)  # ButtonHold pairs
    elastics: list = field(default_factory=list)  # (a, b, relaxed meters, N/m)
    metric_rest: bool = False  # metric changes intrinsic lengths as well as grain
    layers: list = field(default_factory=list)  # one integer per triangle; empty: same layer
    pressures: list = field(default_factory=list)  # Pa per triangle toward its current front
    point_masses: list = field(default_factory=list)  # optional added kg per point, independent of fabric
    garments: list = field(default_factory=list)  # point slices for independent garments sharing a solve
    surface_names: list = field(default_factory=list)  # pieces in permanent sewn-on joins, for refusals
    tacks: list = field(default_factory=list)  # TackHold threads
    seam_info: list[SeamInfo] = field(default_factory=list)  # aligned with seams; optional for raw cloth

    # Generated cloth keeps its outline scale through layout and combining.
    _pattern_unit: float | None = field(default=None, kw_only=True, repr=False)

    def working_unit(self, groups=None):
        if self._pattern_unit == 1:
            return 1.
        if groups is None:
            groups = components(len(self.rest), self.triangles)
        return cloth_scale.unit(self.rest, groups, self.positions, outline_unit=self._pattern_unit)

    @property
    def thickness(self):
        """The thickest fabric on any triangle, in meters. Collision treats all cloth as this thick."""
        return max(self.fabrics[i].thickness for i in np.unique(self.triangle_fabric))


class Simulation(Protocol):
    """A running simulation. Use it from one thread at a time."""

    def set_iterations(self, iterations: int) -> None:
        """Passes over cloth and contacts per ordinary step."""
        ...
    def step(self, seconds: float) -> None: ...
    def hang(self, iterations: int) -> np.ndarray:
        """Relax the sewn cloth together. Return a checked shape or raise SolverError."""
        ...
    def end_hang(self, keep: bool) -> None:
        """Resume stepping from the latest shape, or restore the shape before hang."""
        ...
    def positions(self) -> np.ndarray: ...  # (n, 3)
    def sewn(self) -> bool: ...  # every seam is closed
    def motion(self) -> float: ...  # furthest move in the last step, meters
    def set_rest_scale(self, scale: float) -> float:
        """Uniform rest size relative to start; return the size allowed by stretch."""
        ...
    def set_triangle_rest_scales(self, scales) -> np.ndarray:
        """Triangle rest sizes relative to the simulation's starting rest."""
        ...
    def set_gravity(self, gravity) -> None:
        """Acceleration in m/s²: a scalar along Z, or a three-component vector."""
        ...
    def grab(self, vertices, targets) -> None:
        """Pull vertices toward (k, 3) targets, instead of any held before.

        Hold a patch about 2 cm in radius. A single vertex stretches fine cloth
        into a spike.
        """

    def release(self) -> None: ...
    def set_pins(self, pins) -> None:
        """Replace the persistent patch holds while the cloth keeps running."""
        ...
    def relieve_frame(self) -> np.ndarray:
        """Bounded, collision-checked relief after a frame left points inside."""
        ...
    def set_wind(self, winds) -> None:
        """Replace every wind: (velocity in m/s, gusts, seed) each. Empty: no air."""
        ...
    def close(self) -> None: ...


def components(count, triangles):
    """Label each of `count` points with the lowest point it is connected to."""
    labels = np.arange(count)
    a, b = np.concatenate([triangles[:, :2], triangles[:, 1:]]).T
    while True:
        low = np.minimum(labels[a], labels[b])
        new = labels.copy()
        np.minimum.at(new, labels[a], low)
        np.minimum.at(new, labels[b], low)
        new = new[new]
        if (new == labels).all():
            return labels
        labels = new


def backend():
    """Return the best backend that works here, or raise SolverError."""
    reasons = []
    for name in _BACKENDS:
        module = importlib.import_module(f".{name}", __package__)
        reason = module.unavailable()
        if reason is None:
            return module
        reasons.append(f"{module.NAME}: {reason}")
    raise SolverError("No cloth solver is available. " + " ".join(reasons))


def prepare_join(data, bodies, draped):
    """Return safe starting points or a crossing at an immediate join."""
    if data.seams:
        try:
            engine = backend()
        except SolverError:
            return data.positions, None  # geometry checks work without a solver
        if 'prepare_join' in dir(engine):
            return engine.prepare_join(data, bodies, draped)
    return data.positions, None


def free_motion_damping():
    """Velocity decay per second, measured on a freely coasting sheet."""
    from .runner import STEP

    # The sheet keeps 98.5% of its speed per 1/120 second, above the settling range.
    return -math.log(.985) / STEP


def flat_layout(mesh):
    """Separate panels by a working meter for moving and fixed cloth alike."""
    unit = cloth_scale.mesh_unit(mesh)
    rest = mesh.rest.copy()
    left = 0.0
    for i in range(len(mesh.pieces)):
        own = mesh.vertex_piece == i
        rest[own, 0] += left - rest[own, 0].min()
        left = rest[own, 0].max() + unit
    return rest, unit


def cloth_input(garment, mesh, positions, pin_matrix=None, *, hardware_footprints=None, body_points=None,
                draped=False):
    """Combine a meshed garment and its starting shape.

    Returns (ClothInput, warnings). Each triangle keeps its piece's fabric.
    body_points maps tacks held to the body to their places in the scene.
    draped is None for stored cloth without a record, including older stops.
    """
    from .holds import body_holds
    from .openings import separate
    from .point_holds import pin_holds, button_holds
    from .tacks import tack_holds
    from .hardware_weight import point_masses
    from ..core.sewing import sewn_runs
    from ..core import layers, surface_seams

    pieces = [garment.piece(p) for p in mesh.pieces]
    if not pieces:
        raise SolverError("There are no pieces to simulate.")
    assigned = [p.fabric or garment.default_fabric for p in pieces]
    used = list(dict.fromkeys(assigned))
    fabrics = [next(f for f in garment.fabrics if f.id == key) for key in used]
    triangle_fabric = np.array([used.index(key) for key in assigned])[mesh.triangle_piece]
    warnings = []
    if len({f.friction for f in fabrics}) > 1:
        warnings.append(f"Collision friction is {max(f.friction for f in fabrics):g} for every piece "
                        "(the highest assigned value).")
    if len({f.thickness for f in fabrics}) > 1:
        warnings.append(f"Collision thickness is {max(f.thickness for f in fabrics) * 1000:g} mm "
                        "for every piece (the thickest assigned fabric).")

    metric = rest_metric(garment, mesh)
    for i, piece in enumerate(pieces):
        if piece.interfacing is not None:
            source = fabrics[used.index(assigned[i])]
            facing = piece.interfacing
            warp, weft = source.scaled_bend(facing.bending)
            triangle_fabric[mesh.triangle_piece == i] = len(fabrics)
            fabrics.append(replace(source, stretch_weft=source.stretch_weft * facing.stretch,
                stretch_warp=source.stretch_warp * facing.stretch, shear=source.shear * facing.stretch,
                bend_warp=warp, bend_weft=weft))

    rest, unit = flat_layout(mesh)
    frozen = np.array([p.state == "frozen" for p in pieces])

    def angle(fold):
        return fold.angle if fold.direction == "mountain" else -fold.angle

    folds = {}
    for piece in pieces:
        for line in piece.lines:
            if line.hole or line.fold.angle == 0:
                continue
            for edge in line.edges:
                ids = mesh.edge_vertices[edge.id]
                folds.update((tuple(sorted((a, b))), angle(line.fold)) for a, b in zip(ids, ids[1:]))
    seams = {s.id: s for s in garment.seams}
    chains = sewn_runs(garment, mesh)
    check_sewing(garment, mesh, chains)
    for chain in chains:
        if chain.gap and seams[chain.seam].fold.angle:
            names = [pieces[i].name for i in sorted(set(mesh.vertex_piece[np.r_[chain.a, chain.b]]))]
            message = f"{' and '.join(names)}: sewing to an internal line hinges freely. The seam fold is ignored; set the fold on the internal line instead."
            if message not in warnings:
                warnings.append(message)
    positions = surface_seams.separate(garment, mesh, positions, chains)
    sewn = [(c.a, c.b) for c in chains]
    fixed = frozen[mesh.vertex_piece]
    held, messages = pin_holds(garment, mesh, np.asarray(positions), pin_matrix)
    warnings.extend(messages)
    tacked, messages = tack_holds(garment, mesh, body_points)
    warnings.extend(messages)
    masses, messages = point_masses(garment, mesh, metric, fabrics, triangle_fabric, hardware_footprints)
    warnings.extend(messages)
    levels = layers.contact_layers(garment, pieces, () if draped else chains, mesh.vertex_piece,
                                   positions, unit=unit, stored_faces=mesh.triangles if draped is None else None)
    return ClothInput(
        separate(positions, mesh.triangles, sewn, fixed, unit),
        rest, mesh.triangles, metric, fixed,
        sewn, fabrics, triangle_fabric, folds,
        [0 if c.gap else angle(seams[c.seam].fold) for c in chains],
        body_holds(garment, mesh, np.asarray(positions)), held, button_holds(garment, mesh),
        _elastic_segments(garment, mesh), any(p.shrink_warp or p.shrink_weft or (p.steam is not None and bool(p.steam.values)) for p in pieces),
        [levels[i] for i in mesh.triangle_piece] if len(set(levels)) > 1 else [],
        [pieces[i].pressure if pieces[i].state == 'active' else 0 for i in mesh.triangle_piece]
        if any(p.pressure and p.state == 'active' for p in pieces) else [], masses,
        surface_names=[pieces[i].name for i in sorted({int(mesh.vertex_piece[v]) for c in chains if c.gap
                                                      for v in np.r_[c.a, c.b]})], tacks=tacked,
        seam_info=seam_information(garment, chains), _pattern_unit=unit), warnings


def seam_information(garment, chains):
    """Keep authored names and lengths for the seam runs in a cloth input."""
    from ..core.sewing import side_length

    seams = {s.id: s for s in garment.seams}
    owners = garment.edge_owners()
    result = []
    for chain in chains:
        seam = seams[chain.seam]
        names = dict.fromkeys(owners[s.edge][0].name for s in seam.a + seam.b)
        result.append(SeamInfo(seam.id, ' and '.join(names),
            (side_length(garment, seam.a), side_length(garment, seam.b)), chain.gap))
    return result


def check_sewing(garment, mesh, chains=None):
    """Refuse seams that bring three or more cloth edges together, which no solver step can join."""
    from ..core.sewing import crowded_pieces

    names = crowded_pieces(garment, mesh, chains)
    if names:
        raise SolverError(f"{' and '.join(names)}: more than two cloth edges are sewn together in the same place. "
                          "Remove one of those seams, or sew one piece to an internal line drawn beside the edge.")


def _elastic_segments(garment, mesh):
    from ..core import curves, editing

    owners = garment.edge_owners()
    segments = []
    for elastic in garment.elastics:
        ratio = elastic.relaxed / 100
        for span in elastic.spans:
            piece, edge = owners[span.edge]
            if piece.state != 'active' or span.edge not in mesh.edge_vertices:
                continue
            ids = mesh.edge_vertices[span.edge]
            pattern = mesh.rest[ids]
            lengths = np.linalg.norm(np.diff(pattern, axis=0), axis=1)
            curve = editing.edge_curve(piece, edge)
            if curves.is_line(curve):
                along = np.r_[0, np.cumsum(lengths)] / lengths.sum()
            else:
                along = curves.t_to_fraction(curve, [curves.nearest(curve, p)[0] for p in pattern])
            low, high = sorted((span.start, span.end))
            for j, length in enumerate(lengths):
                if low - 1e-9 <= (along[j] + along[j + 1]) / 2 <= high + 1e-9:
                    segments.append((int(ids[j]), int(ids[j + 1]), length * ratio,
                                     elastic.strength / (length * (1 - ratio))))
    return segments
