# SPDX-License-Identifier: Apache-2.0
"""Draft, place and install a starter without an operator or a 3D View."""

import numpy as np
from mathutils import Matrix, Vector

from ..core import fabrics, meshing, starter_jacket, starter_shirt, starters
from ..core.starters import HUMAN_GUIDE_KINDS, StarterError
from . import body, fabric_look, finish_checks, shape_object, starter_tools as tools, state, store
from .delaunay import cdt


def defaults(context, kind, force_free=False):
    fitted = (None, 1, None, None)
    if not force_free and kind in HUMAN_GUIDE_KINDS:
        fitted = tools._try_human_guides(context, kind)
    guides, facing, surface, _ = fitted
    if guides is not None and kind in HUMAN_GUIDE_KINDS:
        verts = surface.positions if surface is not None else None
        tris = surface.triangles if surface is not None else None
        defaults = starters.measurements_from_guides(kind, guides, verts, tris)
        if kind == "shirt" and facing > 0:
            defaults["sleeve_difference"] *= -1
    else:
        defaults = starters.default_measurements(kind, tools._body_scale(context))
    return defaults, fitted


def around(context, kind, start, end=None, *, target=None):
    """The same two surface hits as a press and drag in Around Body."""
    target = target or context.scene.designblender.body
    if target is None or kind not in starters.AROUND_BODY_KINDS:
        raise StarterError("Choose a body and a tube, skirt or scarf for Around Body")
    mesh, tree = tools._around_body_mesh(context, target)
    point, normal, _, _ = tree.find_nearest(Vector(start))
    section = mesh.find_cross_section(point, normal)
    travel = 0.
    if end is not None:
        point = tree.find_nearest(Vector(end))[0]
        travel = float((np.array(point) - section.point) @ section.direction)
    props, _, _ = tools._measure_drag(mesh, kind, section, travel)
    return props


def build(context, kind, measurements, *, fitted=None, use_guides=False, frame=None,
          at_cursor=False, manual=False, add_to_current=False, fabric=None):
    """Return the root, actual placement and Blender report messages."""
    garment = starters.draft(kind, **measurements)
    if fabric is not None:
        fabrics.apply_preset(garment, garment.default_fabric, fabric)
    root_mat = None
    placed_at_cursor = bool(at_cursor)
    if use_guides and kind in HUMAN_GUIDE_KINDS:
        guides, facing_y, surface, rigid = fitted or tools._try_human_guides(context, kind)
        if guides is not None:
            skin = () if surface is None else (surface.positions, surface.triangles)
            starters.place_on_human_guides(garment, kind, guides, facing_y, *skin)
            if rigid is not None:
                starters.transform_garment_placement(garment, rigid[0], rigid[1])
            placed_at_cursor = False
        else:
            raise StarterError("Choose a body to fit human guides. " + starters.MANUAL_PLACEMENT)
    elif frame is not None:
        root_mat = tools._frame_matrix(*frame)
    else:
        root_mat = Matrix.Translation(Vector(context.scene.cursor.location))
        placed_at_cursor = True
    combined = add_to_current and state.root(context) is not None
    folds = ()
    arranged = None
    if kind == "shirt":
        folds = starter_shirt.folds(garment)
        if root_mat is not None:
            starters.move_guides(garment, np.array(root_mat)[:3, 3], np.array(root_mat)[:3, :3])
        unclear = []
        skin = tools._clearance_surface(context) if use_guides else None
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
        unclear = [] if manual else tools._clear_garment_against_body(context, garment, root_matrix=root_mat)
    if use_guides and context.scene.designblender.body is not None:
        problems = starters.placement_problems(
            garment, kind, *starters.placement_section(kind, garment.guides))
        if unclear or problems:
            why = "Cannot clear the body at " + ", ".join(unclear) if unclear else ". ".join(problems)
            raise StarterError(why + ". " + starters.MANUAL_PLACEMENT)
    if use_guides:
        # Check the real folded collar and rolled sleeves where present.
        mesh, positions = arranged or tools._arrange_starter(garment)
        skin = None
        if kind == "hooded_jacket":
            arranged = mesh, positions
            target = context.scene.designblender.body
            if target is not None:
                skin = body.read(context, target)
        tools._check_starting_pieces(garment, mesh, positions, skin)
        if kind in ("trousers", "tshirt"):
            bent = tools._wrap_starter(context, garment, mesh, positions, mesh.pieces)
            if kind == "trousers" or bent is not positions:
                arranged = mesh, bent
            if kind == "trousers" and not combined:
                surface = tools._clearance_surface(context)
                if surface is not None:
                    tools._check_trouser_stitches(mesh, bent, surface, mesh.pieces)
        if measurements.get("pockets") and skin is not None:
            surface = tools._clearance_surface(context)
            for group in starter_jacket.shoulder_groups(garment, mesh, mesh.pieces):
                positions = starter_jacket.close_shoulders(garment, mesh, positions, surface, group, lift_hood=True)
            arranged = mesh, positions
    warnings = []
    root, _ = tools._install_garment(context, garment, root_matrix=root_mat, add_to_current=add_to_current,
                                     arranged=arranged, folds=folds, warnings=warnings, already_folded=bool(folds))
    if fabric is not None:
        installed = store.load(root)
        fabric_look.set_preset(fabric_look.ensure(root, fabrics.find_fabric(installed, installed.default_fabric)), fabric)
    level, msg = tools._placement_report(
        kind,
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
    reports = [("WARNING", warning) for warning in warnings]
    if msg:
        reports.append((level, msg))
    used = "cursor" if placed_at_cursor else "guides" if use_guides else "around_body"
    return root, used, reports
