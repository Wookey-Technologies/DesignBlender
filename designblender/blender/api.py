# SPDX-License-Identifier: Apache-2.0
"""Headless garment authoring in the current Blender scene. See docs/guide/agents.md."""

from contextlib import contextmanager
from functools import wraps
import json
from pathlib import Path
import tempfile

import bpy
from mathutils import Vector
import numpy as np

from ..core import document, fabrics, starters
from ..export import body_record, sansar, sansar_v3_check
from . import (animation, animation_cache, api_pattern, body, check_tools, drape_record, mannequin_tools,
               sansar_export, shape_object, simulate as simulation, starter_build, state, store)

_FIX = {
    "body_penetration": "Choose a body and move the affected cloth outside it.",
    "body_crossing": "Move the crossing panel clear of the body, including its seam path.",
    "cloth_crossing": "Separate overlapping panels and check fold directions.",
    "garment_crossing": "Separate the garments and check their layer order.",
    "open_seam": "Check the paired ends and clear the stitch path, then simulate.",
    "flipped_seam": "Reverse one sewing side and check which face is outside.",
    "seam_length": "Match the flat sewing lengths or adjust the spans.",
    "finished_crossing": "Enable the finished object, check its clearance and rebuild it.",
    "finished_layers": "Separate the finished layers and check their thickness.",
    "missing_pieces": "Place every active panel in 3D before simulating.",
    "stale_drape": "Simulate again on the current body and pattern.",
    "unsettled": "Simulate on a body until the cloth settles.",
    "refused": "Check placement, scene units and the collision body before retrying.",
    "failed": "Check the last pose for crossings and blocked seams.",
    "triangle_too_small": "Repair tiny faces on the named surface. For cloth, try coarser particle spacing.",
    "seam_stalled": "Clear the stitch path and move the pieces closer together.",
    "timeout": "Increase timeout_s if seams are closing or the cloth is settling. Otherwise check placement.",
    "step_limit": "Inspect the seams and increase max_steps if they are closing.",
    "unknown_starter": "Use a starter ID from catalog().",
}
_PLACEMENT = ("auto", "guides", "around_body", "cursor")
_QUALITY = tuple(name for name, _, _ in simulation._CHOICES if name != "CUSTOM")


def _problem(code, message, *, pieces=(), seams=(), edges=(), values=None):
    values = values or {}
    fix = _FIX.get(code, "Check the arguments and correct the reported problem.")
    if code == "triangle_too_small" and values.get("surface") == "body":
        fix = "Remove tiny faces or simplify the body's collision mesh, then choose the repaired body."
    return dict(code=code, severity="error", message=message,
                where=dict(pieces=list(pieces), seams=list(seams), edges=list(edges)),
                values=values, fix=fix)


def _reply(result=None, *, problems=(), warnings=(), artifacts=()):
    return dict(ok=not problems, result=result, problems=list(problems),
                warnings=list(warnings), artifacts=list(artifacts))


def _call(function):
    """Keep exceptions and Blender and NumPy objects behind the API boundary."""
    @wraps(function)
    def call(*args, **kwargs):
        stage = function.__name__
        try:
            if stage != "catalog":
                context = bpy.context
                if not hasattr(context.scene, "designblender"):
                    raise ValueError("Call designblender.register() first")
                if context.mode != 'OBJECT' or simulation.running() or animation.running():
                    raise ValueError("Stop simulation and switch to Object Mode first")
                context.view_layer.update()
            reply = function(*args, **kwargs)
            # Check the actual wire representation, including non-finite values.
            return _plain(dict(reply, stage=stage))
        except Exception as error:
            return dict(_reply(problems=[_problem(stage + "_error", str(error))]), stage=stage)
    return call


def _plain(data):
    return json.loads(json.dumps(data, allow_nan=False, default=_numbers))


def _numbers(value):
    if isinstance(value, Vector):
        return list(value)
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _root():
    root = state.root(bpy.context)
    if root is None:
        raise ValueError("Create or choose a garment first")
    return root


def _defaults(kind):
    values = starters.default_measurements(kind)
    if kind in ("shirt", "hooded_jacket"):
        values["pockets"] = False
    if kind == "shirt":
        values["shaping"] = 0.
    return values


@_call
def catalog():
    units = dict(style="choice", panels="count", flare="ratio", sweep="ratio", shaping="ratio", pockets="boolean")
    choices = {}
    for kind, name, _ in starters.STARTER_KINDS:
        values = _defaults(kind)
        choices[kind] = dict(name=name, measurements={
            key: dict(default=value, unit=units.get(key, "m")) for key, value in values.items()})
    return _reply(dict(schema_version=document.SCHEMA_VERSION, starters=choices, fabrics=list(fabrics.PRESETS),
                       mannequins=mannequin_tools.NAMES, placement_modes=_PLACEMENT,
                       around_body=starters.AROUND_BODY_KINDS, guides=starters.HUMAN_GUIDE_KINDS,
                       quality_presets=_QUALITY, finding_codes=_FIX))


def _import_obj(path, name):
    if name is None:
        bpy.ops.wm.obj_import(filepath=str(path))
        return None

    # Blender can rename Cube to Cube.001 even if the file contains both.
    # Give each source object its own temporary label before importing.
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / path.name
        labels = []
        with path.open('rb') as source, copy.open('wb') as out:
            for line in source:
                fields = line.partition(b'#')[0].strip().split(None, 1)
                if fields and fields[0] == b'o':
                    label = f"{copy.parent.name}_{len(labels)}"
                    labels.append((fields[1].decode() if len(fields) == 2 else '', label))
                    line = f"o {label}\n".encode()
                out.write(line)
        if not labels and name == path.stem:
            bpy.ops.wm.obj_import(filepath=str(path))
            return None
        matches = [label for original, label in labels if original == name]
        if len(matches) != 1:
            raise ValueError(f"Expected one OBJ object named {name!r}, found {len(matches)}")
        bpy.ops.wm.obj_import(filepath=str(copy))
        return matches[0]


def _load_body(path, name):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"Body file not found: {path}")
    label = None
    before = set(bpy.data.objects)
    if path.suffix.lower() == ".blend":
        with bpy.data.libraries.load(str(path)) as (source, loaded):
            loaded.objects = [n for n in source.objects if name is None or n == name]
        objects = [obj for obj in loaded.objects if obj]
    elif path.suffix.lower() == ".obj":
        label = _import_obj(path, name)
        objects = [obj for obj in bpy.data.objects if obj not in before]
    else:
        raise ValueError("Choose a mesh in the scene, a .blend file or a .obj file")
    meshes = [obj for obj in objects if obj.type == "MESH" and (label is None or obj.name == label)]
    selected = meshes[0] if len(meshes) == 1 else None
    imported = set(bpy.data.objects) - before
    # Keep the whole evaluation chain, including targets of constraints,
    # modifiers and drivers on the mesh or its armature.
    keep = set()
    if selected is not None:
        dependencies = {}
        for data, users in bpy.data.user_map().items():
            for user in users:
                dependencies.setdefault(user, []).append(data)
        pending = [selected]
        while pending:
            item = pending.pop()
            if item not in keep:
                keep.add(item)
                pending.extend(dependencies.get(item, ()))
        keep &= imported
    for obj in imported - keep:
        bpy.data.objects.remove(obj, do_unlink=True)
    if selected is None:
        raise ValueError("Choose a file with one mesh or give its object_name")
    if label is not None:
        selected.name = selected.data.name = name
    # Unlinked objects can disappear when the next command reopens the file.
    for obj in keep:
        if obj.name not in bpy.context.scene.objects:
            bpy.context.collection.objects.link(obj)
    return selected, keep


@contextmanager
def _body_mesh(source, object_name=None, *, mannequin=None):
    context = bpy.context
    if abs(context.scene.unit_settings.scale_length - 1) > 1e-6:
        raise ValueError("Set Unit Scale to 1.0")
    if (source is None) == (mannequin is None):
        raise ValueError("Give either a body source or a mannequin")
    target = context.scene.objects.get(source) if isinstance(source, str) else source
    if target is None and mannequin is None:
        mannequin = mannequin_tools.source_name(source)
    imported = ()
    if mannequin is not None:
        if object_name is not None:
            raise ValueError("Use object_name only with a file")
        if mannequin not in mannequin_tools.NAMES:
            raise ValueError("Choose a mannequin from " + ", ".join(mannequin_tools.NAMES))
        if message := mannequin_tools.collection_error(context.collection):
            raise ValueError(message)
        target = mannequin_tools.append(context, mannequin)
    elif target is None or isinstance(target, Path):
        target, imported = _load_body(source, object_name)
    else:
        target = target.original
    try:
        if imported or mannequin is not None:
            context.view_layer.update()
        if target.type != "MESH" or store.is_root(target.parent):
            raise ValueError("Choose a mesh other than the garment")
        yield target
    except Exception:
        if mannequin is not None:
            mannequin_tools.discard(target)
        for obj in imported:
            bpy.data.objects.remove(obj, do_unlink=True)
        raise


@_call
def use_body(source=None, object_name=None, *, mannequin=None):
    """Use a scene mesh, a file or a shipped body such as mannequin:female."""
    context = bpy.context
    repairs = []
    with _body_mesh(source, object_name, mannequin=mannequin) as target:
        visible = body.read(context, target, require_closed=False)
        collision = body.read(context, target, report=repairs.append, repeat_report=True)
    context.scene.designblender.body = target
    edges = np.sort(visible.triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    closed = np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2)
    xyz = collision.positions
    return _reply(dict(name=target.name, bounds_m=[xyz.min(0), xyz.max(0)], closed=closed,
                       collision_closed=True, repairs=repairs, triangles=len(collision.triangles),
                       mesh_sha256=body_record.mesh_sha256(xyz, collision.triangles)), warnings=repairs)


@_call
def move_to_body(target, grade=False):
    """Place the current cloth on a second mesh and check the starting pose."""
    from . import retarget_tools
    context, root = bpy.context, _root()
    if not isinstance(grade, bool):
        raise ValueError("Use true or false for grade")
    with _body_mesh(target) as mesh:
        source = retarget_tools.source_body(context, root, mesh)
        result, warnings = retarget_tools.move(context, root, source, mesh, grade)
    try:
        findings, problems = _checks(context, root)
    except Exception as error:
        # The placement is already in the scene. Keep its details in the reply.
        findings, problems = [], [_problem("check_error", f"Garment moved. Check Garment failed: {error}")]
    return _reply(dict(result, findings=findings), problems=problems, warnings=warnings)


@_call
def new_garment(starter, measurements=None, fabric=None, placement="auto"):
    context = bpy.context
    if starter not in starters.STARTER_IDS:
        return _reply(problems=[_problem("unknown_starter", f"Unknown starter {starter!r}")])
    mode = placement["mode"] if isinstance(placement, dict) else placement
    if mode not in _PLACEMENT:
        raise ValueError(f"Choose a placement from {_PLACEMENT}")
    check_tools.mark_guide_miss(context)
    values = _defaults(starter)
    measurements = {} if measurements is None else measurements
    for key in measurements:
        if key not in values:
            raise ValueError(f"Unknown {starter} measurement {key!r}")
    frame = fitted = None
    guides = False
    if mode == "around_body":
        if not isinstance(placement, dict) or "start" not in placement:
            raise ValueError("Around Body needs a start point and an optional end point in world space")
        props = starter_build.around(context, starter, placement["start"], placement.get("end"))
        frame = [np.asarray(props["frame_" + name], np.float32) for name in ("center", "direction", "radial")]
        values.update({key: props[key] for key in values if key in props})
        if starter == "tube":
            values.update(start_max_radius=props["start_max_radius"], end_max_radius=props["end_max_radius"])
        else:
            values["max_radius"] = props["start_max_radius"]
    else:
        defaults, fitted = starter_build.defaults(context, starter, mode == "cursor")
        guides = fitted[0] is not None
        if mode == "guides" and not guides:
            raise ValueError("Choose a body and a starter that supports guides")
        values.update(defaults)
    values.update(measurements)
    # Match Blender's FloatProperty precision before drafting.
    values = {k: float(np.float32(v)) if isinstance(v, (float, np.floating)) else v
              for k, v in values.items()}
    root, used, reports = starter_build.build(context, starter, values, fitted=fitted, use_guides=guides,
                                             frame=frame, manual=mode == "cursor", fabric=fabric)
    warnings = [message for level, message in reports if level == "WARNING" or used == "cursor"]
    if mode == "auto" and used == "cursor" and not warnings:
        warnings.append("No guides were used. Check placement at the 3D cursor.")
    return _reply(dict(api_pattern.describe(root), placement_used=used), warnings=warnings)


@_call
def get_garment_json():
    return _reply(api_pattern.describe(_root()))


@_call
def set_garment_json(data):
    return _reply(api_pattern.replace(bpy.context, data))


@_call
def edit(ops):
    # Convert values echoed in the reply before any edit reaches the scene.
    return _reply(api_pattern.edit(bpy.context, _root(), _plain(list(ops))))


@_call
def simulate(quality="PREVIEW", max_steps=5000, timeout_s=600):
    context = bpy.context
    if quality.upper() not in _QUALITY:
        raise ValueError(f"Choose a quality from {_QUALITY}")
    settings = context.scene.designblender_simulation
    previous = settings.spacing, settings.substeps, settings.iterations, settings.settle
    result = None
    try:
        settings.quality = quality.upper()
        result = simulation.run_to_settled(context, max_steps=max_steps, timeout_s=timeout_s)
    finally:
        if result is None or result["state"] == "refused":
            settings.spacing, settings.substeps, settings.iterations, settings.settle = previous
    warnings = result["warnings"].copy()
    if result["hang_warning"]:
        warnings.append(result["hang_warning"])
    problems = []
    if not result["settled"]:
        details = result.pop("problem", None)
        if details:
            problems.append(_problem(**details))
        else:
            problems.append(_problem(result["state"], result["error"], values={"steps": result["steps"]}))
    return _reply(result, problems=problems, warnings=warnings)


def _checks(context, root, *, display=False):
    garment = store.load(root)
    findings = check_tools.collect(context, root, display=display)
    problems = []
    for row in findings:
        if not row["count"] and not row["skipped"]:
            continue
        detail = row["detail"]
        seams = [s[0] if isinstance(s, list) else s for s in detail.get("seams", [])]
        edges = detail.get("edges")
        if edges is None:
            edges = sorted({span.edge for seam in garment.seams if seam.id in seams for span in seam.a + seam.b})
        problems.append(_problem(row["kind"], row["message"], pieces=row["pieces"], seams=seams,
                                 edges=edges, values=dict(detail, count=row["count"], skipped=row["skipped"])))
    present = shape_object.piece_ids(root)
    missing = [p.id for p in garment.pieces if p.state != "off" and p.id not in present]
    if missing:
        problems.append(_problem("missing_pieces", "Pieces missing from the cloth", pieces=missing))
    return findings, problems


@_call
def check():
    findings, problems = _checks(bpy.context, _root())
    return _reply(dict(findings=findings), problems=problems)


@_call
def measure(sections=None):
    from . import api_measure
    return _reply(api_measure.measure(bpy.context, _root(), sections))


@_call
def render(views=("front", "side", "back", "three_quarter", "pattern"), size=800, folder=".",
           facing=sansar.DEFAULT_FACING):
    from . import api_render
    images = api_render.render(bpy.context, _root(), views, size, folder, facing)
    return _reply(dict(images=images), artifacts=images.values())


@_call
def export_sansar(path, facing, part_budget=None, body_gap_mm=None, hold_without_stitches=None):
    context, root = bpy.context, _root()
    obj = shape_object.find(root)
    record = drape_record.read(obj.data) if obj else None
    if not record or not record["settled"]:
        return _reply(problems=[_problem("unsettled", "No settled drape on a body")])
    target = context.scene.designblender.body
    skin = body.read(context, target) if target else None
    if (not skin or animation_cache.enabled(obj)
            or record["meshSha256"] != body_record.mesh_sha256(skin.positions, skin.triangles)
            or obj.data.get(drape_record.CLOTH_KEY) != drape_record.cloth_key(
                root[store.PROPERTY], shape_object.read(obj))):
        return _reply(problems=[_problem("stale_drape", "The cloth or body has changed")])
    findings, problems = _checks(context, root)
    if problems:
        return _reply(dict(findings=findings), problems=problems)
    path = Path(path).expanduser().resolve()
    if part_budget is not None and (type(part_budget) is not int or part_budget < 0):
        raise ValueError("Use a whole number of part triangles, zero or more")
    if body_gap_mm is not None and type(body_gap_mm) not in (int, float):
        raise ValueError("Use a number of millimeters for the body gap")
    if hold_without_stitches is not None and type(hold_without_stitches) is not bool:
        raise ValueError("Use true or false for hold_without_stitches")
    parts = {}
    warnings = sansar_export.export(context, root, str(path), facing=facing, part_budget=part_budget, part_report=parts,
                                    body_gap=None if body_gap_mm is None else body_gap_mm / 1000,
                                    hold_without_stitches=hold_without_stitches)
    ext = sansar_v3_check.check(path.read_bytes())["extensions"]["SANSAR_cloth"]
    return _reply(dict(schema_version=ext["schemaVersion"], particles=ext["particleCount"], part_triangles=parts),
                  warnings=warnings, artifacts=[str(path)])
