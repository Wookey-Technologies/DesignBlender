# SPDX-License-Identifier: Apache-2.0
"""Run one CLI request on Blender's main thread."""

import json
from pathlib import Path
import traceback

import bpy

from .. import api
from . import state
from .cli_commands import CATALOG, COMMANDS, NAMES, UsageError, parse, read_json, validate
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


def _call(method, args):
    reply = getattr(api, method)(**args)
    if _status(reply) == 2:
        reply["problems"][0]["fix"] += f" See designblender help {NAMES[method]}."
    return reply


def _catalog(filters):
    reply = api.catalog()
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
    if starter in CATALOG["around_body"]:
        placement = dict(mode="around_body", start=[.1, 0, .2], end=[.1, 0, 0])
    return dict(body="body.blend", starter=starter, placement=placement, measurements={}, edits=[],
                simulate=dict(quality="Preview"), render=dict(size=800), facing="-Y", output="build/" + starter)


def _object(value, name):
    if not isinstance(value, dict):
        raise UsageError(f"Expected a JSON object for {name}")
    return value


def _stages(spec, parent, folder):
    """Translate a job into calls with the same parameters as the individual commands."""
    job = spec.copy()
    job.pop("output", None)
    body = job.pop("body", None)
    if isinstance(body, str):
        body = dict(source=body)
    body = validate(COMMANDS["body.use"], _object(body, "body")).copy()
    body["source"] = str(parent / Path(body["source"]).expanduser())
    calls = [("body.use", body)]
    if "document" in job:
        data = job.pop("document")
        if isinstance(data, str):
            data = read_json(parent / Path(data).expanduser())
        calls.append(("garment.set", dict(data=data)))
    else:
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
    facing = job.pop("facing", "-Y")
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


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _build(path):
    path = Path(path).expanduser().resolve()
    spec = _object(read_json(path), "spec")
    output = spec.get("output", path.stem)
    if not isinstance(output, str) or not output:
        raise UsageError("Give output a folder name")
    folder = (path.parent / Path(output).expanduser()).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    report = folder / "report.json"
    if report == path:
        raise UsageError("Choose an output folder that will not overwrite the spec")
    try:
        calls = _stages(spec, path.parent, folder)
    except UsageError as error:
        reply = _usage("build", error)
    else:
        reply = dict(ok=True, stage="build", result={}, warnings=[], problems=[], artifacts=[])
        for method, args in calls:
            stage = _call(method, args)
            reply["result"][method] = _summary(stage["result"])
            reply["warnings"].extend(stage["warnings"])
            reply["artifacts"].extend(stage["artifacts"])
            if not stage["ok"]:
                reply.update(ok=False, stage=stage["stage"], problems=stage["problems"])
                break
    reply["artifacts"].append(str(report))
    _write(report, reply)
    return reply


def _session(folder, cmd, args):
    folder = Path(folder).expanduser().resolve()
    scene = folder / "scene.blend"
    if scene.is_file():
        try:
            opened = bpy.ops.wm.open_mainfile(filepath=str(scene), load_ui=False, use_scripts=False)
        except RuntimeError as error:
            raise UsageError(f"Cannot open {scene}: {error}") from error
        if "FINISHED" not in opened:
            raise UsageError(f"Cannot open {scene}")
    elif cmd["method"] not in ("use_body", "new_garment", "set_garment_json"):
        raise UsageError("Start a session with body.use, new or set")
    reply = _call(cmd["method"], args)
    if reply["ok"] and cmd["saves"]:
        folder.mkdir(parents=True, exist_ok=True)
        if "FINISHED" not in bpy.ops.wm.save_as_mainfile(filepath=str(scene), check_existing=False):
            raise OSError(f"Cannot save {scene}")
        reply["artifacts"].append(str(scene))
        if state.root(bpy.context):
            pattern = api.get_garment_json()
            if not pattern["ok"]:
                return pattern
            document = folder / "document.json"
            _write(document, pattern["result"]["document"])
            reply["artifacts"].append(str(document))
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
                words = ["help", _command(words)[0]["name"]] if words[0] in NAMES else ["help", *words]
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
            reply = _call(cmd["method"], args)
        return _status(reply), reply
    except (UsageError, OSError) as error:
        return 2, _usage(stage, error)
    except Exception as error:
        traceback.print_exc()
        return 3, _error(stage, "internal_error", error, "Check Blender's error log.")
