# SPDX-License-Identifier: Apache-2.0
"""Starter garments: 3D sidebar panel, Pattern Editor button, Add menu,
Around Body click-and-drag placement, and user-saved starters.
"""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import bpy
import gpu
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Menu, Operator, Panel, PropertyGroup, SpaceView3D
from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

from ..core import body_guides, checks, colorways, document, drape, folding, meshing, placement, starter_jacket, starter_shirt, starters
from ..core.editing import EditError
from ..core.starters import AROUND_BODY_KINDS, HUMAN_GUIDE_KINDS, STARTER_IDS, STARTER_KINDS, StarterError
from . import body, finish_checks, fold_tools, graphic_look, saved_files, starter_looks, shape_object, state, store
from .delaunay import cdt

_SAVED_PREFIX = "saved:"
_RING_COLOR = (0.15, 0.85, 1.0, 0.95)
_END_RING_COLOR = (1.0, 0.65, 0.15, 0.95)
_AXIS_COLOR = (1.0, 0.85, 0.25, 0.85)
_MAX_STARTER_BYTES = 8 * 1024 * 1024

_starter_items_cache = []
_saved_list_cache = None     # both kept by saved_files.listing
_saved_name_cache = {}
_clearance_cache = OrderedDict()  # (id_v, shape_v, id_t, shape_t) -> BodyClearanceSurface
_custom_starters_dir = None  # optional override for tests


# --- Saved starter storage ----------------------------------------------------


def starters_dir(create=False):
    """Return the user's saved-starters folder in the extension data directory."""
    if _custom_starters_dir is not None:
        folder = Path(_custom_starters_dir)
        if create:
            folder.mkdir(parents=True, exist_ok=True)
        return folder
    return saved_files.folder("starters", create)


def _normalize_starter_name(name):
    return saved_files.clean_name(name, "starter", StarterError)


def _safe_stem(name):
    """Portable, collision-free ASCII filename stem for any Unicode starter name."""
    return saved_files.stem(_normalize_starter_name(name), "starter")


def _starter_path(name, create_dir=False):
    folder = starters_dir(create=create_dir)
    return folder / (_safe_stem(name) + ".json")


def _read_starter_display_name(path):
    """Read `starter_name` from a saved starter JSON file, regardless of key order."""
    return saved_files.read_name(path, "starter_name", _MAX_STARTER_BYTES)


def list_saved_starters():
    """Return sorted list of (display_name, Path) for saved starter files, cached by stat."""
    global _saved_list_cache
    entries, _saved_list_cache = saved_files.listing(
        starters_dir(), _saved_list_cache, _saved_name_cache, _read_starter_display_name)
    return entries


def save_starter_file(root, name, overwrite=False):
    """Serialize `root`'s garment (without draped shape) atomically to the starters folder."""
    display_name = _normalize_starter_name(name)
    path = _starter_path(display_name, create_dir=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"A starter named '{display_name}' already exists")

    garment = store.load(root)
    frames = shape_object.manual_frames(root)
    keep_guides = bool(frames or fold_tools.folded(root) or any(starters.tshirt_bodices(garment))
                       or any(starters.trouser_panels(garment)))
    clean = starters.prepare_for_save(garment, root_matrix=np.array(root.matrix_world, dtype=float),
                                      preserve_guides=keep_guides, manual_frames=frames)
    payload = {"starter_name": display_name}
    payload.update(json.loads(document.dumps(clean)))

    images_meta = {}
    links = root.get(graphic_look.IMAGES, {})
    used_keys = colorways.image_keys(clean)
    for key in sorted(used_keys):
        img = links.get(key)
        if img is not None:
            images_meta[key] = {
                "name": img.name,
                "filepath": bpy.path.abspath(img.filepath) if img.filepath else "",
                "alpha_mode": img.alpha_mode,
                "colorspace": img.colorspace_settings.name,
            }
    if images_meta:
        payload["images"] = images_meta
    folds = {item: side for item, side in fold_tools.fold_sides(root).items() if folding.find(clean, item) is not None}
    if folds:
        payload["folds"] = folds

    try:
        library = starter_looks.save(root, path)
        if library:
            payload["colorway_library"] = library
        saved_files.write_json(path, payload, starter_looks.TEMPORARY)
        saved_files.remove_companions(path, starter_looks.ENDING, keep=library)
    except OSError as error:
        raise StarterError(f"Could not save starter: {error}") from error
    return path


def load_starter_file(path):
    """Read and validate a saved starter JSON file, returning (garment, images_meta, display_name)."""
    path = Path(path)
    if not path.is_file():
        raise StarterError(f"Starter file '{path.name}' is missing")
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise StarterError(f"Could not read starter file: {error}") from error
    if len(raw) > _MAX_STARTER_BYTES:
        raise StarterError("Starter file is too large")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise StarterError("Starter file is not valid UTF-8 text") from error

    try:
        data = json.loads(text)
    except ValueError as error:
        raise StarterError(f"Starter file is broken JSON: {error}") from error
    if not isinstance(data, dict) or "schema_version" not in data:
        raise StarterError("File is not a DesignBlender starter")
    version = data.get("schema_version")
    if type(version) is int and version > document.SCHEMA_VERSION:
        raise StarterError(
            f"Starter requires a newer DesignBlender (format version {version}; "
            f"this add-on supports up to {document.SCHEMA_VERSION})"
        )

    try:
        garment = document.loads(text)
    except document.DocumentError as error:
        raise StarterError(f"Starter file is invalid: {error}") from error

    images_meta = data.get("images") if isinstance(data.get("images"), dict) else {}
    library = data.get('colorway_library')
    if library:
        if not saved_files.owns(path, library, starter_looks.ENDING):
            raise StarterError('Saved colorway material library has an invalid name')
        images_meta[starter_looks.META] = str(path.parent / library)
    display_name = data.get("starter_name") if isinstance(data.get("starter_name"), str) else path.stem
    return garment, images_meta, display_name


def load_starter_folds(path):
    """The fold lines that a saved starter was folded along."""
    folds = json.loads(Path(path).read_bytes().decode("utf-8-sig")).get("folds", [])
    if isinstance(folds, dict):
        return {item: side for item, side in folds.items() if isinstance(item, str) and isinstance(side, bool)}
    return dict.fromkeys((item for item in folds if isinstance(item, str)), False) if isinstance(folds, list) else {}


def _restore_graphic_images(root, garment, piece_ids, images_meta, mapping=None):
    """Relink saved graphic image references on `root`, returning missing image names."""
    if not images_meta:
        return []
    missing = []
    key_cache = {}
    mapping = mapping or {}
    images_meta = {mapping.get(key, key): value for key, value in images_meta.items()}
    for pid in piece_ids:
        piece = garment.piece(pid)
        candidates = list(piece.graphics)
        for look in garment.colorways:
            candidates.extend(look.graphics[g.id] for g in piece.graphics if g.id in look.graphics)
        for graphic in candidates:
            if not graphic.image or graphic.image not in images_meta:
                continue
            if graphic.image in key_cache:
                graphic.image = key_cache[graphic.image]
                continue
            meta = images_meta[graphic.image]
            if not isinstance(meta, dict):
                graphic.image = None
                continue
            img = _find_or_load_image(meta)
            if img is None:
                missing.append(meta.get("name") or meta.get("filepath") or graphic.image)
                key_cache[graphic.image] = None
                graphic.image = None
            else:
                new_key = graphic_look.link_image(root, garment, img)
                key_cache[graphic.image] = new_key
                graphic.image = new_key
    return missing


def _find_or_load_image(meta):
    filepath = meta.get("filepath") or ""
    name = meta.get("name") or ""
    if filepath:
        abs_target = str(Path(filepath).resolve())
        for img in bpy.data.images:
            if img.filepath and str(Path(bpy.path.abspath(img.filepath)).resolve()) == abs_target:
                return img
        if Path(filepath).is_file():
            try:
                img = bpy.data.images.load(filepath, check_existing=True)
                if meta.get("alpha_mode"):
                    img.alpha_mode = meta["alpha_mode"]
                if meta.get("colorspace"):
                    try:
                        img.colorspace_settings.name = meta["colorspace"]
                    except TypeError:
                        pass
                return img
            except RuntimeError:
                pass
    if name and name in bpy.data.images:
        return bpy.data.images[name]
    return None


# --- Scene & body helpers -----------------------------------------------------


def _body_scale(context):
    """Estimate scale relative to a 1.70 m human from the chosen Body mesh."""
    target = context.scene.designblender.body
    if target is None:
        return 1.0
    try:
        surface = body.read(context, target, require_closed=False)
    except body.BodyError:
        return 1.0
    extent = np.ptp(surface.positions, axis=0)
    size = float(extent.max())
    return max(size / 1.70, 1e-3) if size > 1e-4 else 1.0


def _clearance_surface(context):
    """Return cached BodyClearanceSurface for the scene's chosen Body, or None."""
    target = context.scene.designblender.body
    if target is None:
        return None
    surface = None
    try:
        surface = body.read(context, target, require_closed=True)
    except body.BodyError:
        try:
            surface = body.read(context, target, require_closed=False)
        except body.BodyError:
            return None
    key = (id(surface.positions), surface.positions.shape, id(surface.triangles), surface.triangles.shape)
    cached = _clearance_cache.get(key)
    if cached is not None:
        _clearance_cache.move_to_end(key)
        return cached
    bsurf = starters.prepare_body_clearance(surface.positions, surface.triangles)
    if bsurf is not None:
        _clearance_cache[key] = bsurf
        while len(_clearance_cache) > 4:
            _clearance_cache.popitem(last=False)
    return bsurf


def _clear_garment_against_body(context, garment, root_matrix=None, folds=()):
    """Push any overlapping pieces outward from the chosen Body by the least margin."""
    bsurf = _clearance_surface(context)
    if bsurf is None:
        return []
    mesh = meshing.build(garment, cdt)
    world = np.eye(4, dtype=float) if root_matrix is None else np.array(root_matrix, dtype=float)
    # A saved fold can fit snugly, especially at the neck. Keep its seam
    # together unless the pieces actually intersect the body.
    owners = garment.edge_owners()
    folded = {piece.id for seam in garment.seams if seam.id in folds for span in seam.a + seam.b
              if (piece := owners[span.edge][0]).placement and piece.placement.guide}
    panels = [pid for pid in mesh.pieces if pid not in folded]
    unclear, _ = starters.clear_pieces_from_body(garment, mesh, bsurf, root_matrix=world, piece_ids=panels)
    if folded:
        blocked, _ = starters.clear_pieces_from_body(garment, mesh, bsurf, root_matrix=world,
                                                    piece_ids=folded, margin=0.0)
        unclear.extend(blocked)
    return unclear


def _turned_body(surface, *, exact=False):
    """The body turned to stand across X, and the matrix that turns it back.

    The guides need the arms along X. Returns None if they already are, or if
    the body is not clearly wider one way.
    """
    flat = surface.positions[np.unique(surface.triangles), :2]
    spread, axes = np.linalg.eigh(np.cov(flat.T))
    angle = math.atan2(axes[1, 1], axes[0, 1])
    angle = (angle + math.pi / 2) % math.pi - math.pi / 2  # the wide axis has no front or back
    if not exact and abs(angle - math.copysign(math.pi / 2, angle)) < math.radians(2):
        angle = math.copysign(math.pi / 2, angle)
    if not exact and (spread[1] < 1.3 * spread[0] or abs(angle) < math.radians(10)):
        return None
    c, s = math.cos(angle), math.sin(angle)
    back = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return SimpleNamespace(positions=surface.positions @ back, triangles=surface.triangles), back


def _fit_starter_guides(surface):
    fitted = body_guides.fit(surface.positions, surface.triangles)
    body_guides.check_starter_fit(surface.positions, surface.triangles, fitted)
    return fitted


def _try_human_guides(context, kind=None):
    """Return `(guides, facing_y, body_surface, rigid_transform)`.

    When a Body is chosen, always fits the Body afresh (never reusing guides
    from another garment). Align the body for measurement and turn the
    garment back afterwards. Without a Body, reuse the current garment's
    guides with its Empty's move, rotation and uniform scale.
    """
    target = context.scene.designblender.body
    facing_setting = context.scene.designblender_placement.facing if hasattr(context.scene, "designblender_placement") else "AUTO"
    facing_y = 1
    if facing_setting == "POS_Y":
        facing_y = 1
    elif facing_setting == "NEG_Y":
        facing_y = -1

    if target is not None:
        surface = body.read(context, target, require_closed=True)
        turned = _turned_body(surface, exact=kind in ("hooded_jacket", "shirt", "trousers"))
        rigid = None
        if turned is not None:
            surface, rigid = turned[0], (np.zeros(3), turned[1])
        if facing_setting == "AUTO":
            try:
                facing_y = body.facing(surface.positions, surface.triangles)
            except body.BodyError:
                facing_y = 1
        try:
            fitted = _fit_starter_guides(surface)
        except body_guides.GuideError as error:
            from . import check_tools
            detail = error.for_facing(facing_y)
            if kind == "trousers":
                if error.missed is not None:
                    detail = "Body extends past the torso and arm guides"
                detail += ". Sizing trousers uses all six human guides"
            elif error.guide == "Neck":
                detail = "Cannot place the neck opening. " + detail
            if error.missed is not None:
                points = error.missed if rigid is None else error.missed @ rigid[1].T
                check_tools.mark_guide_miss(context, points)
                detail += ". See orange marks (Esc to clear)"
            raise StarterError(f"{target.name} — {detail}. " + starters.MANUAL_PLACEMENT) from error
        guides = [
            document.Guide(
                f"guide-{idx}", name,
                tuple(float(v) for v in loc), tuple(float(v) for v in rot),
                float(length), float(r0), float(r1),
            )
            for idx, (name, loc, rot, length, r0, r1) in enumerate(fitted, 1)
        ]
        return guides, facing_y, surface, rigid

    # No body chosen: reuse the current garment's human guides with its Empty transform.
    cur_root = state.root(context)
    if cur_root is None:
        return None, facing_y, None, None
    try:
        g = store.load(cur_root)
        if not g.guides or not any(item.name == "Torso" for item in g.guides):
            return None, facing_y, None, None
        if kind == "shirt" and not {"Neck", "Left Arm", "Right Arm"} <= {item.name for item in g.guides}:
            return None, facing_y, None, None
        scale = shape_object.size_factor(cur_root)
        frames = shape_object.manual_frames(cur_root)
        if frames:
            g = starters.prepare_for_save(g, preserve_guides=True, manual_frames=frames)
    except (document.DocumentError, placement.PlacementError):
        return None, facing_y, None, None

    world = np.array(shape_object.world_matrix(cur_root), dtype=float)
    rot_m = world[:3, :3] / scale
    trans = world[:3, 3]
    scaled_guides = starters.scale_guides(g.guides, scale) if abs(scale - 1.0) > 1e-6 else list(g.guides)
    is_identity = np.allclose(rot_m, np.eye(3), atol=1e-6) and np.allclose(trans, 0.0, atol=1e-6)
    rigid = None if is_identity else (trans, rot_m)
    return scaled_guides, facing_y, None, rigid


def _frame_matrix(center, direction, radial=None):
    """4x4 world matrix placing garment +Z along `direction` and +Y along `radial`."""
    z_axis = starters._unit(direction)
    if radial is not None:
        y_vec = np.asarray(radial, dtype=float)
        y_vec = y_vec - float(y_vec @ z_axis) * z_axis
        if float(np.linalg.norm(y_vec)) > 1e-6:
            y_axis = y_vec / float(np.linalg.norm(y_vec))
        else:
            y_axis = body_guides._plane_basis(z_axis)[0]
    else:
        ref = np.array([0.0, 1.0, 0.0]) if abs(z_axis[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        y_axis = starters._unit(ref - float(ref @ z_axis) * z_axis)
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= float(np.linalg.norm(x_axis))
    mat = Matrix.Identity(4)
    for row in range(3):
        mat[row][0] = float(x_axis[row])
        mat[row][1] = float(y_axis[row])
        mat[row][2] = float(z_axis[row])
        mat[row][3] = float(center[row])
    return mat


def _arrange_starter(garment, root_matrix=None):
    """Place the cloth and roll any jacket sleeves before replaying folds."""
    ready = [p.id for p in garment.pieces if p.placement is not None]
    mesh = meshing.build(garment, cdt, ready)
    frame = SimpleNamespace(matrix_world=Matrix.Identity(4) if root_matrix is None else root_matrix)
    positions = np.empty((len(mesh.rest), 3))
    for i, pid in enumerate(mesh.pieces):
        own = mesh.vertex_piece == i
        positions[own] = shape_object.placed_positions(frame, garment, garment.piece(pid), mesh.rest[own])
    return mesh, starter_jacket.starting_positions(garment, mesh, positions, mesh.pieces)


def _wrap_starter(context, garment, mesh, positions, piece_ids):
    """Keep the guide placement if bending the cloth would cause crossings."""
    selected = set(piece_ids).intersection(mesh.pieces)
    for torso, a, b in starters.tshirt_bodices(garment):
        if a.id not in selected or b.id not in selected:
            continue
        rows = np.isin(mesh.vertex_piece, (mesh.pieces.index(a.id), mesh.pieces.index(b.id)))
        bent = starters.tshirt_shoulders(torso, (a, b), positions[rows])
        if bent is None:
            continue
        skin = _clearance_surface(context)
        if skin is None:
            continue
        candidate = positions.copy()
        candidate[rows] = bent
        moving = rows[mesh.triangles].any(axis=1)
        if not starters.placement_blocked(mesh, candidate, moving, skin, .25 * garment.particle_distance):
            positions = candidate
    for torso, panels in starters.trouser_panels(garment):
        if not all(p.piece.id in selected for p in panels):
            continue
        skin = _clearance_surface(context)
        if skin is None:
            continue
        candidate = starters.trouser_positions(torso, panels, garment.size_base, mesh, positions, skin)
        if candidate is None:
            continue
        moving = np.isin(mesh.triangle_piece, [mesh.pieces.index(p.piece.id) for p in panels])
        candidate = _fit_under_cloth(torso, mesh, candidate, moving, skin)
        if not starters.placement_blocked(mesh, candidate, moving, skin, .001 * torso.length):
            positions = candidate
    return positions


def _fit_under_cloth(torso, mesh, points, moving, skin):
    """Leave existing cloth alone. If it cuts the waist, bring the waist closer to the skin."""
    fixed = mesh.triangles[~moving]
    if not len(fixed) or not checks.check_surface_crossings(points, mesh.triangles[moving], points, fixed).count:
        return points
    tree = BVHTree.FromPolygons(skin.verts.tolist(), skin.tris.tolist(), all_triangles=True)
    rows = np.unique(mesh.triangles[moving])
    up = placement.rotation_matrix(torso.rotation)[:, 2]
    height = (points[rows] - torso.location) @ up / torso.length
    # Fade out the adjustment across the fork, leaving the legs open.
    blend = np.clip(.5 + height / .14, 0., 1.)
    rows = rows[blend > 0]
    if not len(rows):
        return points
    delta = points[rows] - np.array([tree.find_nearest(Vector(p))[0] for p in points[rows]])
    distance = np.linalg.norm(delta, axis=1)
    amount = np.maximum(0., 1 - .008 * torso.length / np.maximum(distance, 1e-12))
    result = points.copy()
    result[rows] -= delta * (blend[blend > 0] * amount)[:, None]
    return result


def _check_trouser_stitches(mesh, positions, skin, piece_ids):
    """Even when the panels are clear, an inseam can pull straight through a leg."""
    tree = BVHTree.FromPolygons(skin.verts.tolist(), skin.tris.tolist(), all_triangles=True)
    for chain in mesh.chains:
        if mesh.pieces[mesh.vertex_piece[chain.a[0]]] not in piece_ids:
            continue
        for a, b in zip(positions[chain.a], positions[chain.b]):
            delta = Vector(b - a)
            if delta.length and tree.ray_cast(Vector(a), delta.normalized(), delta.length)[0] is not None:
                raise StarterError("A trouser seam would sew through the body. " + starters.MANUAL_PLACEMENT)


def _check_starting_pieces(garment, mesh, positions, skin=None):
    found = checks.check_cloth_crossings(positions, mesh.triangles, mesh.chains)
    problem = "The starting pieces cross"
    if not found.count and skin is not None:
        found = checks.check_surface_crossings(positions, mesh.triangles, skin.positions, skin.triangles)
        if not found.count:
            found = checks.check_body_penetration(skin.positions, skin.triangles, positions)
        problem = "The starting pieces cross the body"
    if found.count:
        names = [garment.piece(mesh.pieces[i]).name for i in np.unique(mesh.vertex_piece[found.vertices])]
        raise StarterError(f"{problem} ({', '.join(names)}). Adjust the measurements. " + starters.MANUAL_PLACEMENT)


def _install_garment(context, garment, root_matrix=None, add_to_current=False, images_meta=None, folds=(), warnings=None,
                     arranged=None, already_folded=False):
    """Create a new active garment or merge into the current one, and sync its 3D shape."""
    cur_root = state.root(context)
    missing_images = []
    warnings = [] if warnings is None else warnings
    folds = folds if isinstance(folds, dict) else dict.fromkeys(folds, False)

    def install_folds(root, mapping):
        if root_matrix is not None and folds:
            shape_object.bind_manual_guides(root, [mapping[g.id] for g in garment.guides if g.id in mapping])
        items = {mapping.get(item, item): side for item, side in folds.items()}
        warnings.extend(fold_tools.install(context, root, items, already_folded=already_folded))

    def starting(root, target, new_ids, mapping):
        if arranged is None:
            return None
        mesh, positions, left_out = shape_object.starting_shape(root, target, reset=new_ids)
        source, points = arranged
        shape = drape.Shape([mapping[pid] for pid in source.pieces], source.vertex_piece,
                            source.rest, source.triangles, points)
        transferred, _ = drape.transfer(shape, mesh)
        own = np.isin(mesh.vertex_piece, [mesh.pieces.index(pid) for pid in shape.pieces])
        positions[own] = transferred[own]
        if root != cur_root:
            return mesh, positions, left_out
        # Check the actual transferred triangles before changing the active garment.
        for torso, panels in starters.trouser_panels(target):
            ids = {panel.piece.id for panel in panels}
            if not ids.issubset(new_ids):
                continue
            moving = np.isin(mesh.triangle_piece, [mesh.pieces.index(pid) for pid in ids])
            skin = _clearance_surface(context)
            if skin is None:
                blocked = checks.check_cloth_crossings(positions, mesh.triangles, moving=moving).count
            else:
                positions = _fit_under_cloth(torso, mesh, positions, moving, skin)
                blocked = starters.placement_blocked(mesh, positions, moving, skin, .001 * torso.length)
                if not blocked:
                    _check_trouser_stitches(mesh, positions, skin, ids)
            if blocked:
                raise StarterError("No room for the trousers under the existing cloth. Move it or add a separate garment.")
        return mesh, positions, left_out

    if add_to_current and cur_root is not None:
        # Bake any uniform Empty scale first so world-sized incoming pieces merge accurately.
        if abs(shape_object.size_factor(cur_root) - 1.0) > 1e-6:
            # Applying size writes the pattern. Test the fit in world space first
            # so a refusal also leaves a pending scale alone.
            if arranged is not None and any(starters.trouser_panels(garment)):
                preview = store.load(cur_root)
                starting(cur_root, preview, *starters.merge_garment(preview, garment))
            shape_object.apply_size(cur_root)
        target = store.load(cur_root)
        incoming = garment
        src_matrix = Matrix.Identity(4) if root_matrix is None else root_matrix
        rel = np.array(shape_object.world_matrix(cur_root).inverted() @ src_matrix, dtype=float)
        if not np.allclose(rel, np.eye(4), atol=1e-6):
            rot_rel = rel[:3, :3]
            u_s, _, vt_s = np.linalg.svd(rot_rel)
            rot_ortho = u_s @ vt_s
            if np.linalg.det(rot_ortho) < 0:
                u_s[:, -1] *= -1
                rot_ortho = u_s @ vt_s
            for piece in incoming.pieces:
                if piece.placement is not None and piece.placement.guide is None:
                    loc = rel[:3, :3] @ np.asarray(piece.placement.location, dtype=float) + rel[:3, 3]
                    rot = rot_ortho @ placement.rotation_matrix(piece.placement.rotation)
                    piece.placement = document.Placement(
                        guide=None,
                        location=tuple(float(v) for v in loc),
                        rotation=body_guides.matrix_to_quat(rot),
                    )
        new_ids, mapping = starters.merge_garment(target, incoming)
        prepared = starting(cur_root, target, new_ids, mapping)
        if images_meta:
            if starter_looks.META in images_meta:
                missing_images = starter_looks.install(cur_root, target, mapping, images_meta)
            else:
                missing_images = _restore_graphic_images(cur_root, target, new_ids, images_meta, mapping)
        store.save(cur_root, target)
        shape_object.sync(cur_root, target, reset=new_ids, starting=prepared)
        install_folds(cur_root, mapping)
        state.selection.clear()
        state.selection.update(new_ids)
        state.redraw(context)
        return cur_root, missing_images

    fresh = document.Garment(name=garment.name, default_fabric='', fabrics=[], particle_distance=garment.particle_distance)
    _, mapping = starters.merge_garment(fresh, garment, replace_default_fabric=True)
    root = store.create(context, fresh)
    if root_matrix is not None:
        loc, rot, _ = root_matrix.decompose()
        root.location = loc
        root.rotation_mode = "QUATERNION"
        root.rotation_quaternion = rot
        bpy.context.view_layer.update()
    if images_meta:
        loaded = store.load(root)
        if starter_looks.META in images_meta:
            missing_images = starter_looks.install(root, loaded, mapping, images_meta)
        else:
            missing_images = _restore_graphic_images(root, loaded, [p.id for p in loaded.pieces], images_meta, mapping)
        store.save(root, loaded)
        fresh = loaded
    context.scene.designblender.garment = root
    ids = [p.id for p in fresh.pieces]
    shape_object.sync(root, fresh, reset=ids, starting=starting(root, fresh, ids, mapping))
    install_folds(root, mapping)
    if context.mode == "OBJECT":
        for obj in context.selected_objects:
            obj.select_set(False)
        root.select_set(True)
        context.view_layer.objects.active = root
    state.selection.clear()
    state.selection.update(p.id for p in fresh.pieces)
    state.redraw(context)
    return root, missing_images


# --- Settings property group --------------------------------------------------


def _starter_enum_items(self, context):
    global _starter_items_cache
    items = [(kind, label, desc) for kind, label, desc in STARTER_KINDS]
    saved = list_saved_starters()
    if saved:
        items.append(("", "Saved Starters", ""))
        # Before Shirt, Blender stored 0..8 for built-ins and 10 onward
        # for saved files. The heading used the slot now occupied by Shirt.
        for number, (display, path) in enumerate(saved, 10):
            items.append((_SAVED_PREFIX + str(path), display, f"Saved starter: {display}", number))
    _starter_items_cache = items
    return items


_POCKET_LABELS = {"hooded_jacket": "Patch Pockets", "shirt": "Chest Pocket"}
_POCKET_DESCRIPTION = "Sew two lower pockets on the jacket or one left chest pocket on the shirt"


class StarterSettings(PropertyGroup):
    starter: EnumProperty(
        name="Starter",
        description="Built-in or saved starter garment",
        items=_starter_enum_items,
    )
    pockets: BoolProperty(name="Patch Pockets", description=_POCKET_DESCRIPTION, default=False)


# --- Shared measurement properties mixin --------------------------------------


_SHIRT_FIELDS = ("chest_girth", "hem_girth", "length", "shoulder_width", "neck_girth",
                 "armhole_depth", "sleeve_length", "cuff_girth", "ease")
_JACKET_FIELDS = ("chest_girth", "hem_girth", "length", "shoulder_width", "neck_width", "armhole_depth",
                  "sleeve_length", "cuff_girth", "band_width", "hood_height", "hood_depth", "ease")


class _MeasurementProps:
    kind: EnumProperty(
        name="Garment",
        items=[(k, label, desc) for k, label, desc in STARTER_KINDS],
        default="tshirt",
    )
    add_to_current: BoolProperty(
        name="Add to Current Garment",
        description="Add pieces to the active garment instead of starting a new one",
        default=False,
    )
    panels: IntProperty(name="Panels", default=4, min=2, max=6)
    pockets: BoolProperty(name="Patch Pockets", description=_POCKET_DESCRIPTION, default=False, options={"SKIP_SAVE"})
    poncho_style: EnumProperty(
        name="Style",
        items=(("round", "Round", "Circular or elliptical poncho"),
               ("square", "Square", "Square or rectangular poncho")),
        default="round",
    )
    start_girth: FloatProperty(name="Start Girth", subtype="DISTANCE", default=0.36, min=0.0001, max=50.0)
    end_girth: FloatProperty(name="End Girth", subtype="DISTANCE", default=0.36, min=0.0001, max=50.0)
    neck_girth: FloatProperty(name="Neck Girth", subtype="DISTANCE", default=0.36, min=0.0001, max=50.0)
    chest_girth: FloatProperty(name="Chest Girth", subtype="DISTANCE", default=0.92, min=0.0001, max=50.0)
    waist_girth: FloatProperty(name="Waist Girth", subtype="DISTANCE", default=0.78, min=0.0001, max=50.0)
    hip_girth: FloatProperty(name="Hip Girth", subtype="DISTANCE", default=0.98, min=0.0001, max=50.0)
    length: FloatProperty(name="Length", subtype="DISTANCE", default=0.58, min=0.0001, max=50.0)
    width: FloatProperty(name="Width", subtype="DISTANCE", default=0.14, min=0.0001, max=50.0)
    shoulder_width: FloatProperty(name="Shoulder Width", subtype="DISTANCE", default=0.38, min=0.0001, max=50.0)
    neck_width: FloatProperty(name="Neck Width", subtype="DISTANCE", default=0.17, min=0.0001, max=25.0)
    armhole_depth: FloatProperty(name="Armhole Depth", subtype="DISTANCE", default=0.22, min=0.0001, max=25.0)
    sleeve_length: FloatProperty(name="Sleeve Length", subtype="DISTANCE", default=0.22, min=0.0001, max=25.0)
    shoulder_drop: FloatProperty(options={"HIDDEN", "SKIP_SAVE"}, default=-1)
    arm_lift: FloatProperty(options={"HIDDEN", "SKIP_SAVE"}, min=0, max=1)
    shaping: FloatProperty(options={"HIDDEN", "SKIP_SAVE"}, min=0, max=1)
    forearm_slope: FloatProperty(options={"HIDDEN", "SKIP_SAVE"}, min=0)
    sleeve_difference: FloatProperty(options={"HIDDEN", "SKIP_SAVE"})
    cuff_girth: FloatProperty(name="Cuff Girth", subtype="DISTANCE", default=0.34, min=0.0001, max=25.0)
    outseam: FloatProperty(name="Outseam", subtype="DISTANCE", default=1.00, min=0.0001, max=50.0)
    thigh_girth: FloatProperty(options={"HIDDEN", "SKIP_SAVE"})
    inseam: FloatProperty(name="Inseam", subtype="DISTANCE", default=0.76, min=0.0001, max=50.0)
    hem_girth: FloatProperty(name="Hem Girth", subtype="DISTANCE", default=0.38, min=0.0001, max=50.0)
    band_width: FloatProperty(name="Band Width", subtype="DISTANCE", default=0.06, min=0.0001, max=5.0)
    hood_height: FloatProperty(name="Hood Height", subtype="DISTANCE", default=0.35, min=0.0001, max=25.0)
    hood_depth: FloatProperty(name="Hood Depth", subtype="DISTANCE", default=0.24, min=0.0001, max=25.0)
    flare: FloatProperty(name="Flare", default=2.0, min=1.0, max=6.0, precision=2)
    sweep: FloatProperty(name="Sweep", default=1.35, min=0.6, max=1.85, precision=2)
    ease: FloatProperty(name="Ease", subtype="DISTANCE", default=0.04, min=0.0, max=20.0)

    # Hidden placement state preserved across redo panel tweaks.
    use_guides: BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})
    use_frame: BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})
    frame_center: FloatVectorProperty(size=3, default=(0.0, 0.0, 0.0), options={"HIDDEN", "SKIP_SAVE"})
    frame_direction: FloatVectorProperty(size=3, default=(0.0, 0.0, 1.0), options={"HIDDEN", "SKIP_SAVE"})
    frame_radial: FloatVectorProperty(size=3, default=(0.0, 1.0, 0.0), options={"HIDDEN", "SKIP_SAVE"})
    start_max_radius: FloatProperty(default=0.0, options={"HIDDEN", "SKIP_SAVE"})
    end_max_radius: FloatProperty(default=0.0, options={"HIDDEN", "SKIP_SAVE"})
    at_cursor: BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})
    initialized: BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})

    def _apply_defaults(self, values):
        for key, val in values.items():
            prop = "poncho_style" if key == "style" else key
            if hasattr(self, prop):
                setattr(self, prop, val)

    def _collect_measurements(self):
        k = self.kind
        if k == "tube":
            kw = {
                "panels": self.panels,
                "start_girth": self.start_girth,
                "end_girth": self.end_girth,
                "length": self.length,
                "ease": self.ease,
            }
            if self.start_max_radius > 0.0:
                kw["start_max_radius"] = self.start_max_radius
            if self.end_max_radius > 0.0:
                kw["end_max_radius"] = self.end_max_radius
            return kw
        if k == "scarf":
            kw = {
                "neck_girth": self.neck_girth,
                "width": self.width,
                "length": self.length,
                "ease": self.ease,
            }
            if self.start_max_radius > 0.0:
                kw["max_radius"] = self.start_max_radius
            return kw
        if k == "poncho":
            return {
                "style": self.poncho_style,
                "neck_girth": self.neck_girth,
                "length": self.length,
                "width": self.width,
                "ease": self.ease,
            }
        if k == "cape":
            return {
                "neck_girth": self.neck_girth,
                "length": self.length,
                "sweep": self.sweep,
                "ease": self.ease,
            }
        if k == "skirt":
            kw = {
                "waist_girth": self.waist_girth,
                "length": self.length,
                "flare": self.flare,
                "ease": self.ease,
            }
            if self.start_max_radius > 0.0:
                kw["max_radius"] = self.start_max_radius
            return kw
        if k == "sleeveless_top":
            return {
                "chest_girth": self.chest_girth,
                "hem_girth": self.hem_girth,
                "length": self.length,
                "shoulder_width": self.shoulder_width,
                "neck_width": self.neck_width,
                "armhole_depth": self.armhole_depth,
                "ease": self.ease,
            }
        if k == "tshirt":
            return {
                "chest_girth": self.chest_girth,
                "hem_girth": self.hem_girth,
                "length": self.length,
                "shoulder_width": self.shoulder_width,
                "neck_width": self.neck_width,
                "armhole_depth": self.armhole_depth,
                "sleeve_length": self.sleeve_length,
                "cuff_girth": self.cuff_girth,
                "ease": self.ease,
            }
        if k == "trousers":
            return {
                "waist_girth": self.waist_girth,
                "hip_girth": self.hip_girth,
                "outseam": self.outseam,
                "inseam": self.inseam,
                "thigh_girth": self.thigh_girth or None,
                "hem_girth": self.hem_girth,
                "ease": self.ease,
            }
        if k == "shirt":
            fields = (*_SHIRT_FIELDS, "arm_lift", "sleeve_difference", "shaping", "forearm_slope", "pockets")
            values = {name: getattr(self, name) for name in fields}
            if self.shoulder_drop >= 0:
                values["shoulder_drop"] = self.shoulder_drop
            return values
        if k == "hooded_jacket":
            return {name: getattr(self, name) for name in (*_JACKET_FIELDS, "pockets")}
        raise StarterError(f"Unknown starter kind {k!r}")

    def _draw_length(self, layout, field):
        name = self.properties.bl_rna.properties[field].name
        row = layout.split(factor=0.5)
        row.label(text=state.length_label(bpy.context, name))
        row.prop(self, field + "_display", text="")

    def _draw_measurements(self, layout):
        k = self.kind
        if k in _POCKET_LABELS:
            layout.prop(self, "pockets", text=_POCKET_LABELS[k])
        if k == "tube":
            layout.prop(self, "panels")
            self._draw_length(layout, "start_girth")
            self._draw_length(layout, "end_girth")
            self._draw_length(layout, "length")
            self._draw_length(layout, "ease")
        elif k == "scarf":
            self._draw_length(layout, "neck_girth")
            self._draw_length(layout, "width")
            self._draw_length(layout, "length")
            self._draw_length(layout, "ease")
        elif k == "poncho":
            layout.prop(self, "poncho_style")
            self._draw_length(layout, "neck_girth")
            self._draw_length(layout, "length")
            self._draw_length(layout, "width")
            self._draw_length(layout, "ease")
        elif k == "cape":
            self._draw_length(layout, "neck_girth")
            self._draw_length(layout, "length")
            layout.prop(self, "sweep")
            self._draw_length(layout, "ease")
        elif k == "skirt":
            self._draw_length(layout, "waist_girth")
            self._draw_length(layout, "length")
            layout.prop(self, "flare")
            self._draw_length(layout, "ease")
        elif k == "sleeveless_top":
            self._draw_length(layout, "chest_girth")
            self._draw_length(layout, "hem_girth")
            self._draw_length(layout, "length")
            self._draw_length(layout, "shoulder_width")
            self._draw_length(layout, "neck_width")
            self._draw_length(layout, "armhole_depth")
            self._draw_length(layout, "ease")
        elif k == "tshirt":
            self._draw_length(layout, "chest_girth")
            self._draw_length(layout, "hem_girth")
            self._draw_length(layout, "length")
            self._draw_length(layout, "shoulder_width")
            self._draw_length(layout, "neck_width")
            self._draw_length(layout, "armhole_depth")
            self._draw_length(layout, "sleeve_length")
            self._draw_length(layout, "cuff_girth")
            self._draw_length(layout, "ease")
        elif k == "trousers":
            self._draw_length(layout, "waist_girth")
            self._draw_length(layout, "hip_girth")
            self._draw_length(layout, "outseam")
            self._draw_length(layout, "inseam")
            self._draw_length(layout, "hem_girth")
            self._draw_length(layout, "ease")
        elif k == "shirt":
            for name in _SHIRT_FIELDS:
                self._draw_length(layout, name)
        elif k == "hooded_jacket":
            for name in _JACKET_FIELDS:
                self._draw_length(layout, name)
        layout.prop(self, "add_to_current")

    def _run_draft_and_install(self, context, *, initialize=False, respect_set=False):
        from . import check_tools
        check_tools.mark_guide_miss(context)
        try:
            fitted = self._init_from_scene(context, respect_set) if initialize else None
            garment = starters.draft(self.kind, **self._collect_measurements())
            root_mat = None
            placed_at_cursor = bool(self.at_cursor)
            if self.use_guides and self.kind in HUMAN_GUIDE_KINDS:
                guides, facing_y, surface, rigid = fitted or _try_human_guides(context, self.kind)
                if guides is not None:
                    skin = () if surface is None else (surface.positions, surface.triangles)
                    starters.place_on_human_guides(garment, self.kind, guides, facing_y, *skin)
                    if rigid is not None:
                        starters.transform_garment_placement(garment, rigid[0], rigid[1])
                    placed_at_cursor = False
                else:
                    raise StarterError("Choose a body to fit human guides. " + starters.MANUAL_PLACEMENT)
            elif self.use_frame:
                root_mat = _frame_matrix(self.frame_center, self.frame_direction, self.frame_radial)
            else:
                root_mat = Matrix.Translation(Vector(context.scene.cursor.location))
                placed_at_cursor = True
            manual = getattr(self, "manual_placement", False)
            combined = self.add_to_current and state.root(context) is not None
            folds = ()
            arranged = None
            if self.kind == "shirt":
                folds = starter_shirt.folds(garment)
                if root_mat is not None:
                    starters.move_guides(garment, np.array(root_mat)[:3, 3], np.array(root_mat)[:3, :3])
                unclear = []
                skin = _clearance_surface(context) if self.use_guides else None
                mesh = meshing.build(garment, cdt)
                if skin is not None:
                    # The two fronts and pocket clear together on the placket guide.
                    placket = next((g.id for g in garment.guides if g.name == "Placket"), None)
                    panels = [p.id for p in garment.pieces if "Collar" not in p.name and p.placement.guide != placket]
                    unclear, _ = starters.clear_pieces_from_body(garment, mesh, skin, piece_ids=panels)
                # Manual placement can overlap the selected body until the
                # user moves it. Never trim the crease to that temporary pose.
                arranged = mesh, starter_shirt.seat_collar(garment, mesh, skin)
            else:
                unclear = [] if manual else _clear_garment_against_body(context, garment, root_matrix=root_mat)
            if self.use_guides and context.scene.designblender.body is not None:
                problems = starters.placement_problems(
                    garment, self.kind, *starters.placement_section(self.kind, garment.guides))
                if unclear or problems:
                    why = "Cannot clear the body at " + ", ".join(unclear) if unclear else ". ".join(problems)
                    raise StarterError(why + ". " + starters.MANUAL_PLACEMENT)
            if self.use_guides:
                # Check the real folded collar and rolled sleeves where present.
                mesh, positions = arranged or _arrange_starter(garment)
                skin = None
                if self.kind == "hooded_jacket":
                    arranged = mesh, positions
                    target = context.scene.designblender.body
                    if target is not None:
                        skin = body.read(context, target)
                _check_starting_pieces(garment, mesh, positions, skin)
                if self.kind in ("trousers", "tshirt"):
                    bent = _wrap_starter(context, garment, mesh, positions, mesh.pieces)
                    if self.kind == "trousers" or bent is not positions:
                        arranged = mesh, bent
                    if self.kind == "trousers" and not combined:
                        surface = _clearance_surface(context)
                        if surface is not None:
                            _check_trouser_stitches(mesh, bent, surface, mesh.pieces)
                if self.pockets and skin is not None:
                    surface = _clearance_surface(context)
                    for group in starter_jacket.shoulder_groups(garment, mesh, mesh.pieces):
                        positions = starter_jacket.close_shoulders(garment, mesh, positions, surface, group, lift_hood=True)
                    arranged = mesh, positions
            warnings = []
            root, _ = _install_garment(context, garment, root_matrix=root_mat, add_to_current=self.add_to_current,
                                       arranged=arranged, folds=folds, warnings=warnings, already_folded=bool(folds))
            for warning in warnings:
                self.report({"WARNING"}, warning)
        except (StarterError, EditError, document.DocumentError, placement.PlacementError, meshing.MeshError,
                body.BodyError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        level, msg = _placement_report(
            self.kind,
            has_body=context.scene.designblender.body is not None,
            at_cursor=placed_at_cursor,
            unclear=unclear,
            combined=combined,
        )
        target = context.scene.designblender.body
        if manual and target is not None:
            try:
                skin = body.read(context, target)
                shape = shape_object.read(shape_object.find(root))
                warning = finish_checks.placement_warning(store.load(root), shape, shape.positions, skin,
                                                          pieces=state.selection)
            except body.BodyError as error:
                warning = str(error)
            if warning:
                level, msg = "WARNING", warning
        if msg:
            self.report({level}, msg)
        return {"FINISHED"}


def _placement_report(kind, has_body, at_cursor, unclear, combined=False):
    """Return `(report_level, message)` for starter placement feedback."""
    cursor_note = ""
    if has_body and at_cursor:
        if kind in HUMAN_GUIDE_KINDS:
            cursor_note = (
                "Manual start at the 3D cursor. Use Place Piece to drag panels around the body. "
                "Check the openings and use pins before simulating."
            )
        else:
            cursor_note = (
                "Added at the 3D cursor. Use Select Whole Garment before G/R/S, or use Around Body."
            )
    if unclear:
        names = ", ".join(unclear)
        clear_note = f"Could not clear {names} from the body; move outward before simulating."
        return "WARNING", f"{cursor_note} {clear_note}".strip()
    if cursor_note:
        return "INFO", cursor_note
    if (kind == "trousers" and combined and has_body) or (kind == "hooded_jacket" and not at_cursor):
        return "INFO", "Simulate with Gravity and Stop When Settled on."
    return "", ""


# Display proxies keep the operator's measurements and redo inputs in meters.
def _measurement_display(field):
    def get(self):
        return f"{getattr(self, field) / state.length_unit(bpy.context)[1]:.7g}"

    def set(self, value):
        meters = state.parse_length(bpy.context, value)
        if meters is not None:
            setattr(self, field, meters)

    return StringProperty(get=get, set=set,
                          description="Length in Garment Unit, or with a unit such as 5in")


for _field in (
    "start_girth", "end_girth", "neck_girth", "chest_girth", "waist_girth", "hip_girth",
    "length", "width", "shoulder_width", "neck_width", "armhole_depth", "sleeve_length",
    "cuff_girth", "outseam", "inseam", "hem_girth", "ease", "band_width", "hood_height", "hood_depth",
):
    _MeasurementProps.__annotations__[_field + "_display"] = _measurement_display(_field)


# --- Add Starter operator -----------------------------------------------------


class DESIGNBLENDER_OT_add_starter(_MeasurementProps, Operator):
    """Add a ready-to-simulate starter garment"""

    bl_idname = "designblender.add_starter"
    bl_label = "Add Starter Garment"
    bl_options = {"REGISTER", "UNDO"}

    manual_placement: BoolProperty(
        name="Manual at Cursor",
        description="Draft at the 3D cursor for hand placement with Place Piece and pins",
        default=False,
        options={"HIDDEN", "SKIP_SAVE"},
    )

    def _init_from_scene(self, context, respect_set=False):
        force_free = self.manual_placement or respect_set and (
            (self.properties.is_property_set("use_guides") and not self.use_guides)
            or (self.properties.is_property_set("use_frame") and self.use_frame)
        )
        self.manual_placement = force_free
        self.use_guides = False
        self.use_frame = False
        self.at_cursor = False
        self.start_max_radius = 0.0
        self.end_max_radius = 0.0

        fitted = (None, 1, None, None)
        if not force_free and self.kind in HUMAN_GUIDE_KINDS:
            fitted = _try_human_guides(context, self.kind)
        guides, facing, surface, _ = fitted
        if guides is not None and self.kind in HUMAN_GUIDE_KINDS:
            verts = surface.positions if surface is not None else None
            tris = surface.triangles if surface is not None else None
            defaults = starters.measurements_from_guides(self.kind, guides, verts, tris)
            if self.kind == "shirt" and facing > 0:
                defaults["sleeve_difference"] *= -1
            self.use_guides = True
        else:
            defaults = starters.default_measurements(self.kind, _body_scale(context))
            if not respect_set or not self.properties.is_property_set("frame_center"):
                self.frame_center = tuple(float(v) for v in context.scene.cursor.location)
            if not respect_set or not self.properties.is_property_set("frame_direction"):
                self.frame_direction = (0.0, 0.0, 1.0)
            if not respect_set or not self.properties.is_property_set("frame_radial"):
                self.frame_radial = (0.0, 1.0, 0.0)
            self.use_frame = True
            self.at_cursor = True

        for key, val in defaults.items():
            prop = "poncho_style" if key == "style" else key
            if hasattr(self, prop) and (not respect_set or not self.properties.is_property_set(prop)):
                setattr(self, prop, val)
        self.initialized = True
        return fitted

    def invoke(self, context, event):
        return self._run_draft_and_install(context, initialize=True)

    def execute(self, context):
        return self._run_draft_and_install(context, initialize=not self.initialized, respect_set=True)

    def draw(self, context):
        self._draw_measurements(self.layout)


# --- Around Body interactive modal operator ------------------------------


def _around_body_mesh(context, target):
    # Collision repair can cap a hole or thicken an open sheet.
    surface = body.read(context, target, require_closed=False)
    mesh = starters.prepare_cross_section_mesh(surface.positions, surface.triangles)
    tree = BVHTree.FromPolygons(surface.positions.tolist(), surface.triangles.tolist(), all_triangles=True)
    return mesh, tree


def _measure_drag(mesh, kind, section, travel):
    """Measure from the ring center once the pointer has moved away from the click."""
    if abs(travel) <= section.drag_threshold:
        return starters.around_body_properties(kind, section), section.center, None

    offset = travel + float((section.point - section.center) @ section.direction)
    if offset * travel <= 0 or abs(offset) <= section.drag_threshold:
        raise StarterError("Drag farther past the start ring")
    sampled = mesh.cross_section_at_offset(section, offset)
    if sampled is not None:
        _, center, _, loop = sampled
    elif kind == "tube":
        raise StarterError("No closed loop on this part. Try a shorter drag")
    else:
        center = section.center + offset * section.direction
        loop = section.loop + offset * section.direction
    props = starters.around_body_properties(kind, section, drag_offset=offset, end_section=sampled)
    return props, center, loop


def _closest_param_on_line(line_origin, line_dir, ray_origin, ray_dir):
    """Signed parameter s along line (line_origin + s * line_dir) closest to ray."""
    d1 = np.asarray(line_dir, dtype=float)
    d2 = np.asarray(ray_dir, dtype=float)
    d2 = d2 / max(float(np.linalg.norm(d2)), 1e-12)
    r = np.asarray(line_origin, dtype=float) - np.asarray(ray_origin, dtype=float)
    a = float(d1 @ d1)
    b = float(d1 @ d2)
    c = float(d2 @ d2)
    d = float(d1 @ r)
    e = float(d2 @ r)
    denom = a * c - b * b
    if abs(denom) < 1e-9:
        return 0.0
    return (b * e - c * d) / denom


def _draw_around_preview(op):
    """Draw the hovered cross-section ring (and dragged length guide) in 3D."""
    loop = op._preview_loop
    if loop is None or len(loop) < 3:
        return
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    viewport = gpu.state.viewport_get()[2:]
    scale = bpy.context.preferences.system.ui_scale

    prev_depth = gpu.state.depth_test_get()
    prev_mask = gpu.state.depth_mask_get()
    prev_blend = gpu.state.blend_get()
    gpu.state.depth_test_set("NONE")
    gpu.state.depth_mask_set(False)
    gpu.state.blend_set("ALPHA")
    try:
        shader.bind()
        shader.uniform_float("viewportSize", viewport)

        ring_pts = np.vstack([loop, loop[:1]]).astype(np.float32).tolist()
        shader.uniform_float("color", _RING_COLOR)
        shader.uniform_float("lineWidth", 3.0 * scale)
        batch_for_shader(shader, "LINE_STRIP", {"pos": ring_pts}).draw(shader)

        if op._dragging and op._drag_end_center is not None:
            axis_pts = [op._locked_section.center.tolist(), op._drag_end_center.tolist()]
            shader.uniform_float("color", _AXIS_COLOR)
            shader.uniform_float("lineWidth", 2.0 * scale)
            batch_for_shader(shader, "LINES", {"pos": axis_pts}).draw(shader)

            end_loop = op._drag_end_loop
            if end_loop is not None and len(end_loop) >= 3:
                end_pts = np.vstack([end_loop, end_loop[:1]]).astype(np.float32).tolist()
                shader.uniform_float("color", _END_RING_COLOR)
                shader.uniform_float("lineWidth", 2.5 * scale)
                batch_for_shader(shader, "LINE_STRIP", {"pos": end_pts}).draw(shader)
    finally:
        gpu.state.depth_test_set(prev_depth)
        gpu.state.depth_mask_set(prev_mask)
        gpu.state.blend_set(prev_blend)


class DESIGNBLENDER_OT_starter_around_body(_MeasurementProps, Operator):
    """Click a point on the body to measure and wrap a starter; drag along a limb to set length"""

    bl_idname = "designblender.starter_around_body"
    bl_label = "Around Body"
    bl_options = {"REGISTER", "UNDO"}

    _section_mesh = None
    _bvh = None
    _handler = None
    _preview_loop = None
    _preview_section = None
    _preview_message = ""
    _dragging = False
    _locked_section = None
    _drag_end_center = None
    _drag_end_loop = None
    _drag_properties = None
    _last_hover_co = None

    @classmethod
    def poll(cls, context):
        if context.area is not None and context.area.type != "VIEW_3D":
            cls.poll_message_set("Use Around Body in the 3D View")
            return False
        if context.scene.designblender.body is None:
            cls.poll_message_set("Choose a Body first")
            return False
        return True

    def _cleanup(self, context):
        if self._handler is not None:
            SpaceView3D.draw_handler_remove(self._handler, "WINDOW")
            self._handler = None
        if context.area is not None:
            context.area.header_text_set(None)
            context.area.tag_redraw()
        self._section_mesh = None
        self._preview_loop = None
        self._preview_section = None
        self._dragging = False
        self._locked_section = None
        self._drag_end_center = None
        self._drag_end_loop = None

    def _raycast_body(self, context, event):
        region, rv3d = context.region, context.region_data
        if region is None or rv3d is None:
            return None, None, None, None
        coord = (event.mouse_region_x, event.mouse_region_y)
        ray_origin = region_2d_to_origin_3d(region, rv3d, coord)
        ray_dir = region_2d_to_vector_3d(region, rv3d, coord)
        loc, norm, _, _ = self._bvh.ray_cast(ray_origin, ray_dir)
        return ray_origin, ray_dir, loc, norm

    def _update_hover(self, context, event):
        _, _, loc, norm = self._raycast_body(context, event)
        if loc is None:
            self._last_hover_co = None
            self._preview_loop = None
            self._preview_section = None
            self._preview_message = "Move pointer over the body — Esc to cancel"
            context.area.header_text_set(self._preview_message)
            context.area.tag_redraw()
            return
        pt = np.array(loc, dtype=float)
        if self._last_hover_co is not None and float(np.linalg.norm(pt - self._last_hover_co)) < 1e-4:
            return
        self._last_hover_co = pt
        if self.kind not in AROUND_BODY_KINDS:
            self._preview_loop = None
            self._preview_section = None
            self._preview_message = "This starter needs fitted guides or Manual at Cursor — Esc to cancel"
            context.area.header_text_set(self._preview_message)
            context.area.tag_redraw()
            return
        try:
            section = starters.find_cross_section(
                self._section_mesh, None,
                pt, np.array(norm, dtype=float),
            )
            self._preview_section = section
            self._preview_loop = section.loop
            girth_txt = state.format_length(context, section.girth)
            self._preview_message = f"Girth {girth_txt} — click and drag along body part to set length (Esc to cancel)"
        except StarterError as error:
            self._preview_section = None
            self._preview_loop = None
            self._preview_message = f"{error} — Esc to cancel"
        context.area.header_text_set(self._preview_message)
        context.area.tag_redraw()

    def _update_drag(self, context, event):
        sec = self._locked_section
        ray_origin, ray_dir, _, _ = self._raycast_body(context, event)
        self._drag_properties = self._drag_end_center = self._drag_end_loop = None
        if ray_origin is None:
            return
        travel = _closest_param_on_line(sec.point, sec.direction, ray_origin, ray_dir)
        try:
            props, self._drag_end_center, self._drag_end_loop = _measure_drag(self._section_mesh, self.kind, sec, travel)
        except StarterError as error:
            self._preview_message = str(error)
            context.area.header_text_set(f"{error} — Esc to cancel")
            context.area.tag_redraw()
            return
        self._drag_properties = props
        girth_txt = state.format_length(context, sec.girth)
        len_txt = state.format_length(context, props["length"])
        extra = ""
        if self.kind == "tube" and self._drag_end_loop is not None:
            extra = f", end {state.format_length(context, props['end_girth'])}"
        context.area.header_text_set(f"Start {girth_txt}{extra}, length {len_txt} — release to create (Esc to cancel)")
        context.area.tag_redraw()

    def invoke(self, context, event):
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"ERROR"}, "Use Around Body in the 3D View")
            return {"CANCELLED"}
        if not self.properties.is_property_set("kind"):
            choice = context.scene.designblender_starters.starter
            if choice in STARTER_IDS:
                self.kind = choice
            else:
                self.kind = "tube"
        if self.kind not in AROUND_BODY_KINDS:
            self.report({"ERROR"}, "Around Body cannot infer this starter's openings from one skin point. "
                        + starters.MANUAL_PLACEMENT)
            return {"CANCELLED"}
        target = context.scene.designblender.body
        try:
            self._section_mesh, self._bvh = _around_body_mesh(context, target)
        except (body.BodyError, StarterError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self._last_hover_co = None
        self._dragging = False
        self._handler = SpaceView3D.draw_handler_add(_draw_around_preview, (self,), "WINDOW", "POST_VIEW")
        context.window_manager.modal_handler_add(self)
        self._update_hover(context, event)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self._cleanup(context)
            return {"CANCELLED"}
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            return {"PASS_THROUGH"}

        if event.type == "MOUSEMOVE":
            if self._dragging:
                self._update_drag(context, event)
            else:
                self._update_hover(context, event)
            return {"RUNNING_MODAL"}

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            if not self._dragging:
                self._update_hover(context, event)
                if self._preview_section is None:
                    self.report({"WARNING"}, self._preview_message or "No closed loop at this point")
                    return {"RUNNING_MODAL"}
                self._locked_section = self._preview_section
                self._drag_properties = None
                self._drag_end_center = self._locked_section.center.copy()
                self._dragging = True
                return {"RUNNING_MODAL"}

        if event.type == "LEFTMOUSE" and event.value == "RELEASE" and self._dragging:
            self._update_drag(context, event)
            self._cleanup(context)
            if self._drag_properties is None:
                self.report({"WARNING"}, self._preview_message)
                return {"CANCELLED"}
            self.at_cursor = False
            self._apply_defaults(self._drag_properties)
            return self.execute(context)

        return {"RUNNING_MODAL"}

    def execute(self, context):
        if self.kind not in AROUND_BODY_KINDS:
            self.report({"ERROR"}, "Around Body cannot infer this starter's openings from one skin point. "
                        + starters.MANUAL_PLACEMENT)
            return {"CANCELLED"}
        return self._run_draft_and_install(context)

    def draw(self, context):
        self._draw_measurements(self.layout)


# --- Saved starter operators --------------------------------------------------


class DESIGNBLENDER_OT_save_starter(Operator):
    """Save the current garment as a reusable starter (without the draped shape)"""

    bl_idname = "designblender.save_starter"
    bl_label = "Save as Starter"
    bl_options = {"REGISTER"}

    name: StringProperty(name="Name", description="Name for this saved starter", default="")
    overwrite: BoolProperty(name="Replace Existing", default=False, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        if state.root(context) is None:
            cls.poll_message_set("Create or choose a garment first")
            return False
        return True

    def invoke(self, context, event):
        if not self.name:
            garment = state.garment(context)
            self.name = garment.name if garment else "Starter"
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "name")
        try:
            exists = bool(self.name.strip()) and _starter_path(self.name).exists()
        except StarterError:
            exists = False
        if exists:
            layout.label(text="A starter with this name already exists.", icon="ERROR")
            layout.prop(self, "overwrite", text="Replace existing starter")

    def execute(self, context):
        root = state.root(context)
        if root is None:
            self.report({"ERROR"}, "Choose a garment to save")
            return {"CANCELLED"}
        try:
            path = save_starter_file(root, self.name, overwrite=self.overwrite)
        except FileExistsError as error:
            self.report({"ERROR"}, f"{error}. Turn on Replace Existing to overwrite it.")
            return {"CANCELLED"}
        except (StarterError, document.DocumentError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Saved starter '{self.name.strip()}'")
        # Select the newly saved starter in the panel dropdown.
        context.scene.designblender_starters.starter = _SAVED_PREFIX + str(path)
        state.redraw(context)
        return {"FINISHED"}


class DESIGNBLENDER_OT_load_saved_starter(Operator):
    """Load a saved starter garment"""

    bl_idname = "designblender.load_saved_starter"
    bl_label = "Load Saved Starter"
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(name="File", subtype="FILE_PATH", options={"HIDDEN"})
    add_to_current: BoolProperty(
        name="Add to Current Garment",
        description="Add pieces to the active garment instead of starting a new one",
        default=False,
    )

    def execute(self, context):
        from . import check_tools
        check_tools.mark_guide_miss(context)
        try:
            garment, images_meta, display_name = load_starter_file(self.filepath)
            garment.name = display_name
            root_mat = Matrix.Translation(Vector(context.scene.cursor.location))
            starters.move_guides(garment, np.array(root_mat)[:3, 3], np.array(root_mat)[:3, :3])
            folds = load_starter_folds(self.filepath)
            unclear = _clear_garment_against_body(context, garment, root_matrix=root_mat, folds=folds)
            arranged = None
            if garment.guides and (folds or any(starters.tshirt_bodices(garment))
                                   or any(starters.trouser_panels(garment))):
                mesh, positions = _arrange_starter(garment, root_mat)
                arranged = mesh, _wrap_starter(context, garment, mesh, positions, mesh.pieces)
            warnings = []
            _, missing = _install_garment(
                context, garment, root_matrix=root_mat,
                add_to_current=self.add_to_current, images_meta=images_meta,
                folds=folds, warnings=warnings, arranged=arranged,
            )
        except (StarterError, EditError, document.DocumentError, placement.PlacementError, meshing.MeshError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if missing:
            warnings.append(f"missing image(s): {', '.join(missing)}")
        if unclear:
            warnings.append(f"could not clear {', '.join(unclear)} from the body")
        if warnings:
            self.report({"WARNING"}, f"Loaded '{display_name}' ({'; '.join(warnings)})")
        else:
            self.report({"INFO"}, f"Loaded starter '{display_name}'")
        return {"FINISHED"}

    def draw(self, context):
        self.layout.prop(self, "add_to_current")


class DESIGNBLENDER_OT_delete_saved_starter(Operator):
    """Delete a saved starter garment"""

    bl_idname = "designblender.delete_saved_starter"
    bl_label = "Delete Saved Starter"
    bl_options = {"INTERNAL"}

    filepath: StringProperty(name="File", subtype="FILE_PATH", options={"HIDDEN"})
    name: StringProperty(name="Name", default="", options={"HIDDEN"})

    def invoke(self, context, event):
        label = self.name or Path(self.filepath).stem
        return context.window_manager.invoke_confirm(
            self, event, message=f"Delete saved starter '{label}'?",
        )

    def execute(self, context):
        path = Path(self.filepath)
        if not path.is_file():
            self.report({"ERROR"}, f"Starter '{self.name or path.stem}' was not found")
            return {"CANCELLED"}
        # Reset dropdown before unlinking so Blender never reads a removed dynamic enum entry.
        settings = context.scene.designblender_starters
        if settings.starter == _SAVED_PREFIX + str(path):
            settings.starter = STARTER_IDS[0]
        try:
            path.unlink()
            saved_files.remove_companions(path, starter_looks.ENDING)
        except OSError as error:
            self.report({"ERROR"}, f"Could not delete starter: {error}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Deleted starter '{self.name or path.stem}'")
        state.redraw(context)
        return {"FINISHED"}


# --- Menus and Panels ---------------------------------------------------------


class DESIGNBLENDER_MT_starters(Menu):
    bl_label = "Garment Starter"

    def draw(self, context):
        layout = self.layout
        for kind, label, _ in STARTER_KINDS:
            op = layout.operator(DESIGNBLENDER_OT_add_starter.bl_idname, text=label)
            op.kind = kind
        layout.separator()
        layout.operator(DESIGNBLENDER_OT_starter_around_body.bl_idname, icon="MESH_CIRCLE")
        saved = list_saved_starters()
        if saved:
            layout.separator()
            for display, path in saved:
                op = layout.operator(DESIGNBLENDER_OT_load_saved_starter.bl_idname, text=display, icon="FILE_BLANK")
                op.filepath = str(path)
        layout.separator()
        layout.operator(DESIGNBLENDER_OT_save_starter.bl_idname, icon="FILE_TICK")


class DESIGNBLENDER_PT_starters(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DesignBlender"
    bl_label = "Starters"
    bl_order = 0

    def draw(self, context):
        from . import check_tools, mannequin_tools, seam_view, simulate

        layout = self.layout
        layout.operator("designblender.open_garment_workspace", icon="WORKSPACE")
        main = context.scene.designblender
        if state.root(context) is not None:
            header, layout = layout.panel("designblender_more_starters", default_closed=True)
            header.label(text="Add garment" if seam_view.narrow(context) else "Add another garment")
            if layout is None:
                return
        settings = context.scene.designblender_starters
        choice = settings.starter or "tube"
        is_saved = choice.startswith(_SAVED_PREFIX)

        if state.root(context) is None:
            mannequin_tools.buttons(layout, context)
            body_row = layout.row()
            body_row.enabled = not simulate.running()
            body_row.prop(main, "body")

        layout.prop(settings, "starter", text="")
        if choice in _POCKET_LABELS:
            layout.prop(settings, "pockets", text=_POCKET_LABELS[choice])
        row = layout.row(align=True)
        if is_saved:
            add = row.operator(DESIGNBLENDER_OT_load_saved_starter.bl_idname, text="Add", icon="ADD")
            add.filepath = choice[len(_SAVED_PREFIX):]
        else:
            add = row.operator(DESIGNBLENDER_OT_add_starter.bl_idname, text="Add", icon="ADD")
            add.kind = choice
            add.pockets = choice in _POCKET_LABELS and settings.pockets
        around = row.operator(DESIGNBLENDER_OT_starter_around_body.bl_idname, text="Around Body", icon="MESH_CIRCLE")
        around.kind = choice if choice in STARTER_IDS else "tube"

        if not is_saved:
            manual = layout.operator(DESIGNBLENDER_OT_add_starter.bl_idname, text="Manual at Cursor")
            manual.kind = choice
            manual.pockets = add.pockets
            manual.manual_placement = True
        if check_tools.guide_miss(context) is not None:
            seam_view.labels(layout.box(), context, "Orange marks show where the body extends past the guides. "
                             "Press Esc to clear them.")

        row = layout.row(align=True)
        row.operator(DESIGNBLENDER_OT_save_starter.bl_idname, text="Save as Starter", icon="FILE_TICK")
        if is_saved:
            path = choice[len(_SAVED_PREFIX):]
            name = next((d for d, p in list_saved_starters() if str(p) == path), Path(path).stem)
            delete = row.operator(DESIGNBLENDER_OT_delete_saved_starter.bl_idname, text="", icon="TRASH")
            delete.filepath = path
            delete.name = name


def _add_menu(self, context):
    self.layout.separator()
    self.layout.operator_menu_enum("designblender.add_mannequin", "kind", text="Mannequin", icon="ARMATURE_DATA")
    self.layout.menu(DESIGNBLENDER_MT_starters.__name__, text="Garment Starter", icon="MOD_CLOTH")


_CLASSES = (
    StarterSettings,
    DESIGNBLENDER_OT_add_starter,
    DESIGNBLENDER_OT_starter_around_body,
    DESIGNBLENDER_OT_save_starter,
    DESIGNBLENDER_OT_load_saved_starter,
    DESIGNBLENDER_OT_delete_saved_starter,
    DESIGNBLENDER_MT_starters,
    DESIGNBLENDER_PT_starters,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_starters = PointerProperty(type=StarterSettings)
    bpy.types.VIEW3D_MT_add.append(_add_menu)


def unregister():
    bpy.types.VIEW3D_MT_add.remove(_add_menu)
    del bpy.types.Scene.designblender_starters
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
