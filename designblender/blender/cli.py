# SPDX-License-Identifier: Apache-2.0
"""Run one CLI request on Blender's main thread."""

from pathlib import Path
import shutil
import sys
import tempfile
import traceback

import bpy

from .. import api
from ..export.sansar import DEFAULT_FACING
from . import mannequin_tools, saved_files, state, store
from .cli_commands import CATALOG, COMMANDS, NAMES, VIEWS, UsageError, parse, read_json, validate
from .cli_help import help_page, search


def _error(stage, code, message, hint):
    problem = dict(code=code, severity="error", message=str(message), values={}, fix=hint,
                   where=dict(pieces=[], seams=[], edges=[]))
    return dict(ok=False, stage=stage, result=None, problems=[problem], warnings=[], artifacts=[])


def _usage(stage, error):
    hint = "Try designblender help"
    if stage and stage != "help":
        hint += " " + stage
    return _error(stage or "cli", "usage", error, hint)


def _status(reply):
    if reply["ok"]:
        return 0
    code = reply["problems"][0]["code"]
    if code == "internal_error":
        return 3
    if code in ("usage", "unknown_starter") or code.endswith("_error"):
        return 2
    return 1


def problem_lines(reply):
    """Short terminal report. The JSON reply keeps every open seam."""
    for problem in reply["problems"]:
        code, values = problem["code"], problem["values"]
        message = " ".join(problem["message"].splitlines())
        if "steps" in values and code != "timeout":
            if code == "triangle_too_small":
                names = [f"{p['garment']}, {p['name']} ({p['piece']})" for p in values.get("triangle_pieces", ())]
                location = values.get("body") or ", ".join(names)
                message = f"A {values['surface']} triangle is too small."
                if location:
                    message += f" Check {location}."
                if "area_mm2" in values:
                    message += f" Smallest area {values['area_mm2']:.4g} mm²."
                message += f" Minimum {values['min_area_mm2']:.9g} mm²."
            elif code == "seam_stalled":
                message = message.removesuffix(" Move the pieces or pull the cloth, then Simulate again.")
            message = f"Step {values['steps']}. {message}"
            if code != "triangle_too_small" and (gaps := values.get("seam_gaps")):
                worst = gaps[0]
                message = message.rstrip(".") + f" ({len(gaps)} open)."
                if code != "seam_stalled":
                    message += (f" Widest gap on {worst['garment']}, {worst['name']} ({worst['seam']}) "
                                f"is {worst['gap_mm']:.4g} mm.")
        yield f"[{code}] {message}"
        yield "  " + problem["fix"]


def _call(method, args):
    reply = getattr(api, method)(**args)
    if _status(reply) == 2:
        reply["problems"][0]["fix"] += f" See designblender help {NAMES[method]}."
    for problem in reply["problems"]:
        if problem["code"] in ("step_limit", "timeout"):
            problem["fix"] = CATALOG["finding_codes"][problem["code"]]
    return reply


def _catalog(filters):
    reply = api.catalog()
    if reply["ok"]:
        reply["result"]["finding_codes"] = CATALOG["finding_codes"]
    if filters and reply["ok"]:
        data = reply["result"]
        name = filters["list"]
        starter = filters.get("starter")
        if name == "measurements":
            items = {k: v["measurements"] for k, v in data["starters"].items()}
            data[name] = items[starter] if starter else items
        elif starter:
            raise UsageError("Only catalog measurements accepts a starter")
        reply["result"] = {name: data[name]}
    return reply


def _template(starter):
    placement = "auto"
    # World points on the shipped Female at the origin.
    if starter == "scarf":
        placement = dict(mode="around_body", start=[0, -.01, 1.58], end=[0, -.1, 1.25])
    elif starter == "skirt":
        placement = dict(mode="around_body", start=[0, -.07, 1.17], end=[0, -.06, .68])
    elif starter == "tube":
        placement = dict(mode="around_body", start=[.37, -.05, 1.25], end=[.45, -.05, 1.12])
    spec = dict(body="mannequin:female", starter=starter, placement=placement, edits=[],
                simulate=dict(quality="Preview"), render=dict(size=800), facing=DEFAULT_FACING,
                output="build/" + starter)
    if starter == "shirt":
        spec["output"] = "build/button-shirt"
    else:
        spec["measurements"] = dict(flare=1.75) if starter == "skirt" else {}
    return spec


def _object(value, name):
    if not isinstance(value, dict):
        raise UsageError(f"Expected a JSON object for {name}")
    return value


def _stages(spec, folder):
    """Translate a job into calls with the same parameters as the individual commands."""
    job = spec.copy()
    job.pop("output", None)
    body = _object(job.pop("body", None), "body")
    calls = [("body.use", body)]
    if "document" in job:
        calls.append(("garment.set", dict(data=job.pop("document"))))
    else:
        # Leave the guides in charge when the user switches to a file.
        if job.get("starter") == "shirt" and "mannequin" in body:
            job.setdefault("measurements", dict(ease=.14, shaping=0))
        fields = [p["name"] for p in COMMANDS["garment.new"]["parameters"]]
        calls.append(("garment.new", {key: job.pop(key) for key in fields if key in job}))
    if "edits" in job:
        calls.append(("garment.edit", dict(ops=job.pop("edits"))))
    calls.append(("simulate", _object(job.pop("simulate", {}), "simulate")))
    calls.append(("check", {}))
    calls.append(("measure", dict(sections=job.pop("sections")) if "sections" in job else {}))
    render = _object(job.pop("render", {}), "render")
    if "folder" in render or "facing" in render:
        raise UsageError("Put output and facing at the top level of the spec")
    facing = job.pop("facing", DEFAULT_FACING)
    calls.append(("render", dict(render, folder=str(folder), facing=facing)))
    calls.append(("export.sansar", dict(path=str(folder / "cloth.glb"), facing=facing)))
    if job:
        raise UsageError(f"Unexpected spec fields: {', '.join(job)}. Use either a starter or a document.")
    return [(COMMANDS[key]["method"], validate(COMMANDS[key], args)) for key, args in calls]


def _summary(result):
    # Keep the fit report small even for a garment with many pattern points.
    if not result or "document" not in result:
        return result
    summary = {k: v for k, v in result.items() if k not in ("document", "pieces", "seams")}
    summary["pieces"] = [dict(id=p["id"], name=p["name"]) for p in result["pieces"]]
    return summary


def _same_file(a, b):
    # Resolve links even for a future file. Existing names can also differ
    # only in case or be hard links to the same file.
    return a.resolve() == b.resolve() or (a.exists() and b.exists() and a.samefile(b))


def _protect(outputs, inputs):
    for path in outputs:
        for source in inputs:
            if _same_file(path, source):
                raise UsageError(f"{path} would overwrite {source}. Choose a different output.")


def _delivery_paths(method, args):
    if method == "export_sansar":
        return [Path(args["path"]).expanduser()]
    if method == "render":
        folder = Path(args.get("folder", ".")).expanduser()
        views = args.get("views", VIEWS)
        if isinstance(views, str):
            views = [views]
        return [folder / (name + ".png") for name in views]
    return []


def _build_inputs(spec, path):
    """Resolve file names before any stage can fail and write a report."""
    inputs = [path]
    if bpy.data.filepath:
        inputs.append(Path(bpy.data.filepath))
    body = spec.get("body")
    if isinstance(body, str):
        body = spec["body"] = dict(source=body)
    if isinstance(body, dict):
        source = body.get("source")
        name = mannequin_tools.source_name(source)
        if name is not None and "mannequin" not in body:
            del body["source"]
            body["mannequin"] = name
        if "mannequin" in body:
            inputs.append(mannequin_tools.LIBRARY)
        if name is None and isinstance(source, str) and source:
            source = path.parent / Path(source).expanduser()
            body["source"] = str(source)
            inputs.append(source)
    scene = None
    if isinstance(spec.get("document"), str) and spec["document"]:
        document = (path.parent / Path(spec["document"]).expanduser()).resolve()
        spec["document"] = document
        inputs.append(document)
        companion = document.parent / "scene.blend"
        if companion.is_file() and _same_file(document, document.parent / "document.json"):
            scene = companion
            inputs.append(scene)
    return inputs, scene


def _open(scene):
    try:
        opened = bpy.ops.wm.open_mainfile(filepath=str(scene), load_ui=True, use_scripts=False)
    except RuntimeError as error:
        raise UsageError(f"Cannot open {scene}: {error}") from error
    if "FINISHED" not in opened:
        raise UsageError(f"Cannot open {scene}")


def _build_placement(scene, document):
    # Around Body stores the frame on the Empty, outside the pattern.
    _open(scene)
    pattern = api.get_garment_json()
    if not pattern["ok"] or pattern["result"]["document"] != document:
        raise UsageError("document.json differs from scene.blend. Apply a copy with session <folder> set first.")
    return state.root(bpy.context).matrix_world.copy()


def _build(path):
    path = Path(path).expanduser().resolve()
    spec = _object(read_json(path), "spec")
    output = spec.get("output", path.stem)
    if not isinstance(output, str) or not output:
        raise UsageError("Give output a folder name")
    folder = (path.parent / Path(output).expanduser()).resolve()
    report = folder / "report.json"
    inputs, scene = _build_inputs(spec, path)
    _protect([report], inputs)
    try:
        if isinstance(spec.get("document"), Path):
            spec["document"] = read_json(spec["document"])
        calls = _stages(spec, folder)
        matrix = _build_placement(scene, spec["document"]) if scene else None
    except UsageError as error:
        reply = _usage("build", error)
    else:
        for method, args in calls:
            _protect(_delivery_paths(method, args), inputs)
        bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
        reply = dict(ok=True, stage="build", result={}, warnings=[], problems=[], artifacts=[])
        for method, args in calls:
            stage = _call(method, args)
            reply["result"][method] = _summary(stage["result"])
            reply["warnings"].extend(stage["warnings"])
            reply["artifacts"].extend(stage["artifacts"])
            if not stage["ok"]:
                reply.update(ok=False, stage=stage["stage"], problems=stage["problems"])
                break
            if method == "set_garment_json":
                if matrix is not None:
                    state.root(bpy.context).matrix_world = matrix
                    bpy.context.view_layer.update()
                else:
                    reply["warnings"].append("No session placement. The garment root starts at the origin. "
                                             "For Around Body use document.json beside its scene.blend.")
    folder.mkdir(parents=True, exist_ok=True)
    reply["artifacts"].append(str(report))
    saved_files.write_json(report, reply, ".report-")
    return reply


def _save_session(scene, document, reply):
    pattern = None
    if state.root(bpy.context):
        pattern = api.get_garment_json()
        if not pattern["ok"]:
            return pattern
    scene.parent.mkdir(parents=True, exist_ok=True)
    # Publish the snapshot first so a failed write cannot commit an edit.
    # Keep Blender's normal save and backups, rolling back on a save error.
    with tempfile.TemporaryDirectory(dir=scene.parent, ignore_cleanup_errors=True) as folder:
        previous = Path(folder) / document.name
        if pattern:
            if document.is_file():
                shutil.copy2(document, previous)
            saved_files.write_json(document, pattern["result"]["document"], ".document-")
        try:
            if "FINISHED" not in bpy.ops.wm.save_as_mainfile(filepath=str(scene), check_existing=False):
                raise OSError(f"Cannot save {scene}")
        except (OSError, RuntimeError) as error:
            if previous.exists():
                previous.replace(document)
            elif pattern:
                document.unlink()
            raise UsageError(f"Cannot save {scene}: {error}") from error
    reply["artifacts"].append(str(scene))
    if pattern:
        reply["artifacts"].append(str(document))
    return reply


def _session(folder, cmd, args):
    folder = Path(folder).expanduser().resolve()
    scene = folder / "scene.blend"
    document = folder / "document.json"
    method = cmd["method"]
    _protect(_delivery_paths(method, args), [scene, document])
    if scene.is_file():
        _open(scene)
    elif scene.exists():
        raise UsageError(f"Expected a Blender file at {scene}")
    elif method not in ("use_body", "new_garment", "set_garment_json"):
        raise UsageError("Start a session with body.use, new or set")
    warning = None
    if method == "new_garment" and store.roots(bpy.context.scene):
        warning = ("The previous garment stays in the scene and may block simulation. "
                   "For a fresh draft run body.use and new in a new session folder.")
        print(warning, file=sys.stderr)
    reply = _call(method, args)
    if warning:
        reply["warnings"].append(warning)
    if reply["ok"] and cmd["saves"]:
        return _save_session(scene, document, reply)
    return reply


def _command(words):
    for count in (2, 1):
        key = " ".join(words[:count])
        if key in NAMES:
            return COMMANDS[NAMES[key]], words[count:]
    raise UsageError(f"Unknown command {words[0]!r}" if words else "Expected a command")


def run(words):
    """Return the process status and the single value to print on stdout."""
    stage = ""
    try:
        as_json = "--json" in words
        words = [w for w in words if w != "--json"]
        if "--help" in words or "-h" in words:
            words = [w for w in words if w not in ("--help", "-h")]
            if words and words[0] == "session":
                words = words[2:] or ["session"]
            if words and words[0] != "help":
                if words[0] in NAMES or " ".join(words[:2]) in NAMES:
                    words = [_command(words)[0]["name"]]
                words = ["help", *words]
        cmd, rest = _command(words or ["help"])
        stage = cmd["name"]
        args = parse(cmd, rest)
        if stage == "help":
            return 0, help_page(args.get("topic", []), as_json)
        if stage == "search":
            return 0, search(args["words"], as_json)
        if stage == "catalog":
            reply = _catalog(args)
        elif stage == "spec.template":
            return 0, _template(args["starter"])
        elif stage == "build":
            reply = _build(args["spec"])
        elif stage == "session":
            cmd, rest = _command(args["command"])
            if not cmd["method"] or cmd["name"] == "catalog":
                raise UsageError("Choose a pattern, fit or delivery command")
            stage = cmd["name"]
            reply = _session(args["folder"], cmd, parse(cmd, rest))
        else:
            if bpy.data.filepath:
                scene = Path(bpy.data.filepath)
                _protect(_delivery_paths(cmd["method"], args), [scene, scene.with_name("document.json")])
            reply = _call(cmd["method"], args)
        return _status(reply), reply
    except (UsageError, OSError) as error:
        return 2, _usage(stage, error)
    except Exception as error:
        traceback.print_exc()
        return 3, _error(stage, "internal_error", error, "Check Blender's error log.")
