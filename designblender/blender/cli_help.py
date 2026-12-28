# SPDX-License-Identifier: Apache-2.0
"""Help topics and local search for the background command line."""

import json
from pathlib import Path
import re

from ..core import document, starters
from ..export.sansar import DEFAULT_FACING
from .cli_commands import CATALOG, COMMANDS, EXIT_CODES, NAMES, UsageError

TOPICS = {
    "spec": """Save 'designblender spec template tshirt' to a JSON file. Paths are relative to that file.
body       Required. Use "mannequin:female" (template default) or "mannequin:male" without a file.
           Or give an OBJ or blend path, or {"source":"model.blend","object_name":"Skin"}.
starter    ID from catalog starters. Optional measurements, fabric and placement as in help new.
           The scarf, skirt and tube points fit the Female neck, waist and forearm.
           Replace both points when changing bodies.
           With no measurements field, shirt uses a straight cut and 14 cm of ease
           on shipped mannequins. Files use fitted values. Give {} to fit either.
document   Instead of a starter and its options, give a garment document object or JSON file path.
           To keep Around Body placement use the session's document.json beside its matching
           scene.blend. A standalone document starts with the garment root at the origin.
edits      Optional ordered array of operations. See help edits.
simulate   Optional object of simulate arguments, e.g. {"quality":"Preview","max_steps":5000}.
sections   Optional measure planes. See help measure.
render     Optional object with views and size. See help render.
facing     Front for pictures and export. Default """ + DEFAULT_FACING + """. See help exporting.
output     Folder for report.json, PNGs and cloth.glb. Defaults to the spec name without .json.
Build always checks after simulation. Read result by API stage and trust only listed artifacts.
Pattern stages list piece IDs and names. Use session and get for the full document.
Example   designblender build shirt.json""",
    "sessions": """Start a new folder or reopen it. Run one command at a time.
Running new again adds a garment. Earlier garments may block simulation.
For a fresh draft use body.use and new in a new folder.
designblender session fit body.use --mannequin female
designblender session fit new tshirt --placement guides
designblender session fit edit '[{"op":"set_particle_distance","distance":0.06}]'
designblender session fit simulate
designblender session fit check
designblender session fit render --folder pictures
designblender session fit export cloth.glb -Y
Successful changes save scene.blend with its workspaces, body, garment transform and drape.
After a failed drape the previous pose remains on disk.
Edit a copy of document.json and use session fit set @copy.json to apply it.
Command paths are relative to the current directory. Without session, changes last one call.""",
    "envelope": """Read ok and stage first. Each problem gives a code, severity, message, where (piece,
seam and edge IDs), values and a fix. Skipped required checks fail too. Search the code.
result may include partial data. warnings are strings. artifacts lists file paths.
Example   designblender search open_seam""",
    "units": """Use Unit Scale 1. World Z is up. Lengths are meters unless a field says mm.
Use [x,y,z] for world points, [x,y] for pattern points and [w,x,y,z] for rotations.
A measurement plane uses a point and normal. Add a seed near the loop to measure.
Example   designblender session fit measure --sections '[{"point":[0,0,1],"normal":[1,0,0]}]'""",
    "bodies": """Choose a mesh in any pose, size or direction. Check bounds_m and collision repairs.
Use move-to-body to transfer a drape. Leave the original body selected and give the new mesh
name or single-mesh file. Add --grade to resize the pattern. Run simulate and check next.
Use body.use --mannequin female or --mannequin male to add a rigged body at the cursor.
An exact scene name takes priority over a shortcut such as mannequin:female.
In a spec use "body":"mannequin:female" or "body":"mannequin:male". See catalog mannequins.
For your own file try body.use model.blend --object-name Skin.
auto tries human guides where supported. Inspect placement_used. Use guides to require a fit.
Guides support """ + ", ".join(CATALOG["guides"]) + """.
For other bodies try cursor and place_piece, or wrap a limb, neck or tail with around_body.
Give a world start and optional end near the skin. Attach a ring if the cloth slips.
Around Body supports """ + ", ".join(CATALOG["around_body"]) + """.
Use catalog measurements <starter> for units. Use true or false without quotes for pockets.
Tube panels range from 2 to 6.
For shirt, shaping goes from 0 for straight sides to 1 for a fitted waist and sleeves.
Pockets force straight sides and sleeves. Raised arms cap shaping at 1 - arm_lift.
Poncho style is round or square. Leave out overrides to keep fitted measurements.
For a forearm tube on Female at the origin, try
designblender session fit new tube --placement '{"mode":"around_body","start":[0.37,-0.05,1.25],"end":[0.45,-0.05,1.12]}'""",
    "quality": """Preview is coarse for quick trials. Normal uses garment spacing. Final resolves finer folds.
Restore the desired particle distance for delivery. Check settled, steps, open_seams and hang_warning.
A timeout stops after the current native call. Look at elapsed_s, timeout_s and steps.
At a step_limit check progress before raising max_steps.
seam_gaps lists open seams, widest first. closing is true for recent progress,
false for little or none, and null when it is too early to tell.
For seam_stalled check the stitch path and the two edge lengths.
For triangle_too_small compare area_mm2 with min_area_mm2 on the named surface.
Repair the collision mesh for a body error. For cloth, check triangle_pieces.
Example   designblender session fit simulate --quality Normal""",
    "exporting": """Use the same front for render and export. Sansar turns that axis toward +Y.
Check coverage, folds, openings and seams in the pictures. Even passing cloth can slip off.
Export needs a settled drape on the current body and fresh passing checks.
After changes, even to color, simulate again before exporting.
Read part_triangles for the cost per item, garment and worn outfit.
Use --part-budget to change the warning for this file (normally 4,000).
Use --body-gap-mm 4 for a shirt or 8 for a jacket to keep skin from showing in Sansar.
Use --hold-without-stitches for facings and pockets sewn onto internal lines, and tacks without thread.
Example   designblender session fit export cloth.glb +X""",
    "edits": """Pass an array of objects. Each has op and the fields below. Lengths are meters.
set_fabric             preset, optional fabric ID (default fabric if omitted)
set_particle_distance  distance
move_point             point ID, position [x,y]
set_edge_length        edge, length
delete_pieces          pieces array
sew                    a and b edges, optional reverse (default true)
attach                 edges array, optional region (default other)
place_piece            piece, location [x,y,z] relative to root, optional rotation [w,x,y,z]
scale_garment          factor about garment origin
Get IDs with garment.get. A unique piece name works too. Edges accept an ID or
{"piece":"Panel 1","edge":"Outline 1"}. Names may change after edits.
Regions   """ + ", ".join(document.ATTACHMENT_REGIONS) + """
Example   designblender session fit edit '[{"op":"set_fabric","preset":"Linen"}]'""",
}

USAGE = """designblender help [command | group | topic] [--json]
designblender search <words> [--json]
designblender build <spec.json>   or   designblender session <folder> <command> ...
Use JSON or @file for structured arguments. For full failure details use --json. See help envelope."""


def _guide():
    package = Path(__file__).resolve().parents[1]
    folder = package / "guide"
    if not folder.is_dir():
        folder = package.parent / "docs/guide"
    for path in sorted(folder.glob("*.md")):
        for section in re.split(r"(?m)(?=^#{1,3} )", path.read_text(encoding="utf-8")):
            if not section.strip():
                continue
            title, _, body = section.strip().partition("\n")
            title = title.lstrip("# ")
            slug = re.sub("[^a-z0-9]+", "-", title.lower()).strip("-")
            yield f"guide.{path.stem.lower()}.{slug}", title, body.strip()


def _parameter(p, *, choices=True):
    label = p["flag"] or p["name"]
    kind = p["type"] + (", " + p["unit"] if p["unit"] else "")
    default = "required" if p["required"] else "default " + json.dumps(p["default"])
    allowed = " Choose " + ", ".join(p["choices"]) + "." if choices and p["choices"] else ""
    return f"  {label} ({kind}, {default})  {p['description']}{allowed}"


def _detail(cmd):
    lines = [cmd["name"] + "  " + cmd["summary"]]
    if cmd["aliases"]:
        lines.append("  Also  " + ", ".join(cmd["aliases"]))
    lines.extend(_parameter(p) for p in cmd["parameters"])
    lines.extend(["  Returns  " + cmd["outputs"], "  Example  " + cmd["example"]])
    if cmd["topic"]:
        lines.append("  See  designblender help " + cmd["topic"])
    return "\n".join(lines)


def help_page(words, as_json):
    topic = " ".join(words).lower()
    topic = NAMES.get(topic, topic)
    commands = [cmd for cmd in COMMANDS.values() if not topic or topic in (cmd["group"], cmd["name"])]
    data = dict(exit_codes=EXIT_CODES, usage=USAGE)
    if not topic:
        data.update(commands=commands, topics=list(TOPICS))
        lines = [USAGE]
        for group in dict.fromkeys(cmd["group"] for cmd in commands):
            lines.append("\n" + group)
            lines.extend(f"  {cmd['name']:16} {cmd['summary']}" for cmd in commands if cmd["group"] == group)
        lines.append("\nTopics  " + ", ".join(TOPICS) + ". Search also finds guide sections.")
    elif commands:
        data.update(commands=commands)
        lines = [_detail(cmd) for cmd in commands]
        if topic in COMMANDS and (page := COMMANDS[topic]["topic"]):
            data.update(topic=page, text=TOPICS[page])
            lines.append(TOPICS[page])
        lines.append("Use JSON or @file for structured arguments.")
    else:
        body = TOPICS.get(topic)
        if topic.startswith("guide."):
            body = next((title + "\n" + text for key, title, text in _guide() if key == topic), None)
        if not body:
            raise UsageError(f"Unknown help topic {topic!r}. Try designblender search.")
        data.update(topic=topic, text=body)
        lines = [body]
    lines.append("\nExit codes  " + "   ".join(f"{k} {v}" for k, v in EXIT_CODES.items()))
    return data if as_json else "\n".join(lines)


def _entries():
    for name, cmd in COMMANDS.items():
        yield "command", name, cmd["summary"], name, " ".join([cmd["group"], *cmd["aliases"], cmd["outputs"]])
        for p in cmd["parameters"]:
            yield "parameter", p["name"], name + " " + _parameter(p, choices=False).strip(), name, ""
    for key, label, description in starters.STARTER_KINDS:
        yield "starter", key, description, "new", label
        for field, info in CATALOG["starters"][key]["measurements"].items():
            yield "measurement", field, f"{key} default {info['default']} {info['unit']}", "catalog", ""
    for name in CATALOG["mannequins"]:
        yield "mannequin", "mannequin:" + name, "body.use --mannequin " + name, "bodies", ""
    for name in CATALOG["fabrics"]:
        yield "fabric", name, "Fabric preset", "new", ""
    for key, fix in CATALOG["finding_codes"].items():
        topic = "quality" if key in ("triangle_too_small", "seam_stalled", "step_limit", "timeout") else "check"
        yield "finding", key, fix, topic, ""
    for name in CATALOG["quality_presets"]:
        yield "quality", name, "Simulation preset", "quality", ""
    for topic, body in TOPICS.items():
        yield "topic", topic, body.splitlines()[0], topic, body
    for key, title, body in _guide():
        yield "guide", title, "", key, body


def _tokens(text):
    return re.findall(r"[^\W_]+", text.casefold())


def _score(term, title, details, body):
    if term in title:
        return 8
    if any(word.startswith(term) for word in title):
        return 5
    if term in details:
        return 3
    return int(any(word.startswith(term) for word in details + body))


def search(words, as_json):
    terms = _tokens(" ".join(words))
    if not terms:
        raise UsageError("Give search at least one word")
    matches = []
    for kind, name, summary, topic, extra in _entries():
        title = _tokens(name)
        details = _tokens(summary)
        body = _tokens(extra)
        scores = [_score(t, title, details, body) for t in terms]
        if all(scores):
            score = sum(scores) + (10 if terms == title else 0)
            if len(terms) > 1 and " ".join(terms) in " ".join(details + body):
                score += 8
            if kind == "guide":
                line = max(extra.splitlines(), key=lambda s: len(set(terms).intersection(_tokens(s))), default="")
                summary = line.strip()[:100]
            matches.append(dict(kind=kind, name=name, summary=summary, topic=topic, score=score))
    matches.sort(key=lambda row: -row["score"])
    if as_json:
        return dict(matches=matches)
    return "\n".join(f"{m['kind']:12} {m['name']}  {m['summary']}  (help {m['topic']})"
                     for m in matches) or "No matches. Try fewer words."
