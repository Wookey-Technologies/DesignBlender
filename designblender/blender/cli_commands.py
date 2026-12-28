# SPDX-License-Identifier: Apache-2.0
"""Command descriptions shared by the parser, help and search."""

import argparse
import inspect
import json
import math
from pathlib import Path

from .. import api
from ..export.sansar import FACINGS

CATALOG = api.catalog()["result"]
for code in ("step_limit", "timeout"):
    CATALOG["finding_codes"][code] += " A session keeps its previous pose."
EXIT_CODES = {0: "success", 1: "simulation or checks failed", 2: "bad input or usage", 3: "internal error"}
COMMANDS = {}


def param(name, kind, description, unit=None, choices=(), *, default=inspect.Parameter.empty):
    return dict(name=name, type=kind, description=description, unit=unit, choices=list(choices), default=default)


def command(name, group, summary, parameters, outputs, example, *, method=None, aliases=(), topic=None, saves=False):
    signature = inspect.signature(method).parameters if method else {}
    for p in parameters:
        key = p["name"]
        if key in signature:
            p["default"] = signature[key].default
        p["required"] = p["default"] is inspect.Parameter.empty
        if p["required"]:
            p["default"] = None
        # The body source stays positional even though --mannequin can replace it.
        flag = key in signature and not p["required"] and key != "source"
        p["flag"] = "--" + key.replace("_", "-") if flag else None
    aliases = list(aliases)
    if method and method.__name__ != name:
        aliases.append(method.__name__)
    if "." in name:
        aliases.append(name.replace(".", " "))
    COMMANDS[name] = dict(name=name, group=group, summary=summary, parameters=parameters, outputs=outputs,
                          example="designblender " + example, method=method.__name__ if method else None,
                          aliases=aliases, topic=topic, saves=saves)


STARTER = param("starter", "string", "Pattern ID.", choices=CATALOG["starters"])
FACING = tuple(key for key, _, _ in FACINGS)
VIEWS = inspect.signature(api.render).parameters["views"].default
PATTERN = "Document, pieces with edge IDs and lengths in m, and seams."

command("help", "discover", "List commands or explain a command, group or topic.",
        [param("topic", "words", "Name from help or search.", default=[])],
        "Text or --json with definitions and exit codes.", "help garment.new --json")
command("search", "discover", "Find commands, parameters, catalog entries, fixes and guide sections.",
        [param("words", "words", "Words to find together, in any order.")],
        "Ranked matches as text or --json.", "search open seam")
command("catalog", "discover", "List mannequins, starters, fabrics, measurements, findings and quality presets.",
        [param("list", "string", "Omit for the full catalog.", default=None,
               choices=("mannequins", "starters", "fabrics", "measurements", "finding_codes", "quality_presets")),
         param("starter", "string", "Limit measurements to this starter.", default=None, choices=CATALOG["starters"])],
        "API catalog or the requested list. Measurements include reference defaults and units.",
        "catalog measurements tshirt", method=api.catalog)

command("spec.template", "jobs", "Print an editable job on the Female mannequin.",
        [STARTER.copy()], "Bare JSON spec. The default body needs no file.",
        "spec template tshirt > shirt.json", topic="spec")
command("build", "jobs", "Drape, check, measure, render and export in one process.",
        [param("spec", "path", "Job JSON file. See help spec.")],
        "report.json, view PNGs and cloth.glb. Stops at the first failed stage.", "build shirt.json", topic="spec")
command("session", "jobs", "Continue a garment in a folder across separate calls.",
        [param("folder", "path", "Workspace to create or reopen."),
         param("command", "command", "One API command with its arguments.")],
        "The command reply. Changes save scene.blend and a document.json snapshot when a garment exists.",
        "session fit new tshirt --placement guides", topic="sessions")

command("body.use", "pattern", "Select a mesh, import a file or add a shipped mannequin.",
        [param("source", "string", "OBJ or blend file, scene mesh name or mannequin:female or mannequin:male."),
         param("object_name", "string", "Source mesh name for a file with several meshes."),
         param("mannequin", "string", "Use this in place of a source and object name.", choices=CATALOG["mannequins"])],
        "Bounds in m, closure, repairs, triangle count and collision mesh hash.",
        "session fit body.use --mannequin female", method=api.use_body, topic="bodies", saves=True)
command("garment.new", "pattern", "Draft a starter. Earlier garments stay in the session and can block simulation.",
        [STARTER.copy(), param("measurements", "object", "Override fitted values. See catalog measurements.", "per key"),
         param("fabric", "string", "Fabric preset. Omit to keep the starter fabric.", choices=CATALOG["fabrics"]),
         param("placement", "placement", "Mode or JSON with mode, start and optional end.", "m",
               CATALOG["placement_modes"])],
        PATTERN + " Check placement_used.", "session fit new tshirt --measurements '{\"ease\":0.09}'",
        method=api.new_garment, aliases=("new",), topic="bodies", saves=True)
command("garment.get", "pattern", "Read the active pattern and IDs.", [], PATTERN,
        "session fit get", method=api.get_garment_json, aliases=("get",))
command("garment.set", "pattern", "Create or replace a pattern from a garment document.",
        [param("data", "object", "Document JSON or @file. Use result.document from get.")],
        PATTERN, "session fit set @pattern.json", method=api.set_garment_json, aliases=("set",), saves=True)
command("garment.edit", "pattern", "Apply an ordered batch of pattern edits.",
        [param("ops", "array", "JSON edit objects. See help edits.", "m for lengths")],
        "Changes by operation. " + PATTERN,
        """session fit edit '[{"op":"set_particle_distance","distance":0.06}]'""",
        method=api.edit, aliases=("edit",), topic="edits", saves=True)

command("garment.move-to-body", "fit", "Move the draped garment onto another body before simulating.",
        [param("target", "string", "Scene mesh name or single-mesh OBJ or blend file."),
         param("grade", "boolean", "Scale the pattern by the new girth divided by the old girth.")],
        "Source, target, mapping method, pattern scale and Check Garment findings.",
        "session fit move-to-body second.blend --grade", method=api.move_to_body,
        aliases=("move-to-body",), topic="bodies", saves=True)
command("simulate", "fit", "Sew and drape until settled or a limit is reached.",
        [param("quality", "string", "Preset, case insensitive.", choices=CATALOG["quality_presets"]),
         param("max_steps", "integer", "Positive step limit.", "steps"),
         param("timeout_s", "number", "Positive time before requesting a stop.", "s")],
        "State, steps, settled, open seams, warnings and error.", "session fit simulate --quality Preview",
        method=api.simulate, topic="quality", saves=True)
command("check", "fit", "Check for crossings, open seams and missing pieces.", [],
        "Findings with counts, details and skipped flags. Failures include locations and fixes.",
        "session fit check", method=api.check, topic="envelope")
command("measure", "fit", "Measure clearance, stretch, seam gaps and girth ease.",
        [param("sections", "array", "Planes with point, normal and optional seed. Default through cloth center.",
               "world m")],
        "Clearance and seam gaps in mm, stretch in percent and girth ease in m. Null ease is inconclusive.",
        """session fit measure --sections '[{"point":[0,0,1.2],"normal":[0,0,1]}]'""",
        method=api.measure, topic="units")

command("render", "delivery", "Save square review pictures of the cloth and flat pattern.",
        [param("views", "views", "One view or a JSON array.", choices=VIEWS),
         param("size", "integer", "Side length, at least 4.", "px"),
         param("folder", "path", "Output directory."),
         param("facing", "string", "World direction of the front.", choices=FACING)],
        "Image paths by view.", "session fit render --views front --folder pictures",
        method=api.render, topic="exporting")
command("export.sansar", "delivery", "Write and validate a Sansar V3 garment.",
        [param("path", "path", "Output GLB file."),
         param("facing", "string", "World direction of the front.", choices=FACING),
         param("part_budget", "integer", "Warn above this many part triangles for this export. Defaults to the garment setting."),
         param("body_gap_mm", "number", "Distance Sansar keeps from the body, 0.1 to 50. Defaults to the garment setting.", "mm"),
         param("hold_without_stitches", "boolean",
               "Share points instead of stitching edges sewn onto internal lines and tacks without thread. "
               "Use --no-hold-without-stitches to stitch them. Defaults to the garment setting.")],
        "Schema version, particles, part triangles by item, garment and outfit, and GLB path.", "session fit export cloth.glb -Y",
        method=api.export_sansar, aliases=("export",), topic="exporting")

NAMES = {key: name for name, cmd in COMMANDS.items() for key in [name, *cmd["aliases"]]}


class UsageError(ValueError):
    pass


def _json(text):
    data = json.loads(text)
    # Reject non-finite coordinates before passing them to Blender.
    json.dumps(data, allow_nan=False)
    return data


def read_json(path):
    try:
        return _json(Path(path).expanduser().read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise UsageError(f"{path}: {error}") from error


def _measurements(starter, values):
    fields = CATALOG["starters"][starter]["measurements"]
    types = {"boolean": ((bool,), "a boolean"), "count": ((int,), "an integer"), "choice": ((str,), "a string")}
    for key, value in values.items():
        if key not in fields:
            raise UsageError(f"Unknown {starter} measurement {key!r}")
        kinds, description = types.get(fields[key]["unit"], ((int, float), "a number"))
        if type(value) not in kinds:
            raise UsageError(f"Expected {description} for {key}")


def validate(cmd, arguments):
    """Check API arguments the same way in a spec and on the command line."""
    parameters = {p["name"]: p for p in cmd["parameters"]}
    for key in arguments:
        if key not in parameters:
            raise UsageError(f"Unknown {cmd['name']} field {key!r}")
    for key, p in parameters.items():
        if key not in arguments:
            if p["required"]:
                raise UsageError(f"Missing {key}")
            continue
        value = arguments[key]
        kind = p["type"]
        if kind == "placement" and isinstance(value, dict):
            if set(value) - {"mode", "start", "end"} or value.get("mode") != "around_body" or "start" not in value:
                raise UsageError("Give around_body a start and optional end")
            value = value["mode"]
        elif kind == "views":
            if isinstance(value, str):
                value = [value]
            if not isinstance(value, list) or not value or any(v not in p["choices"] for v in value):
                raise UsageError(f"Choose views from {p['choices']}")
            continue
        elif key == "quality" and isinstance(value, str):
            value = value.upper()
        expected = {"boolean": (bool,), "integer": (int,), "number": (int, float), "object": (dict,), "array": (list,),
                    "command": (list,), "words": (list,)}.get(kind, (str,))
        if type(value) not in expected or value == "":
            raise UsageError(f"Expected {kind} for {key}")
        if kind in ("integer", "number"):
            if (value < 0 or (value == 0 and key != "part_budget") or (key == "size" and value < 4)
                    or (isinstance(value, float) and not math.isfinite(value))):
                raise UsageError(f"Invalid {key}. {p['description']}")
        if p["choices"] and value not in p["choices"]:
            raise UsageError(f"Choose {key} from {', '.join(p['choices'])}")
    if "measurements" in arguments:
        _measurements(arguments["starter"], arguments["measurements"])
    return arguments


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise UsageError(message)


def parse(cmd, words):
    parser = _Parser(add_help=False, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    for p in cmd["parameters"]:
        kind = p["type"]
        options = {}
        if kind == "words":
            options["nargs"] = "+" if p["required"] else "*"
        elif kind == "command":
            options["nargs"] = argparse.REMAINDER
        elif not p["required"] and not p["flag"]:
            options["nargs"] = "?"
        if kind == "boolean":
            # Unset means the garment's own setting, so that needs a way to say no.
            options["action"] = argparse.BooleanOptionalAction if p["flag"] and p["default"] is None else "store_true"
        if kind in ("number", "integer"):
            options["type"] = float if kind == "number" else int
        parser.add_argument(p["flag"] or p["name"], **options)
    # A displayed flag is a search term too.
    if cmd["name"] == "search" and words[:1] != ["--"]:
        words = ["--", *words]
    # argparse treats negative axes as options, even in positional arguments.
    if any(p["name"] == "facing" for p in cmd["parameters"]):
        words = [" " + w if w in FACING and w.startswith("-") else w for w in words]
    args = vars(parser.parse_args(words))
    for p in cmd["parameters"]:
        key, kind = p["name"], p["type"]
        if key not in args:
            continue
        value = args[key]
        if key == "facing":
            args[key] = value.strip()
        if kind in ("object", "array", "placement", "views"):
            if value.startswith("@"):
                args[key] = read_json(value[1:])
            elif kind in ("object", "array") or value.lstrip().startswith(("[", "{")):
                try:
                    args[key] = _json(value)
                except ValueError as error:
                    raise UsageError(f"{key}: {error}. Use JSON or @file.") from error
    return validate(cmd, args)
