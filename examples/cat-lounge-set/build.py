# SPDX-License-Identifier: Apache-2.0
"""Draft, sew and export the cat lounge set on the Female mannequin."""

import argparse
from importlib import import_module
import math
from pathlib import Path
import sys
import tempfile
import time

import bpy
from mathutils import Matrix, Quaternion, Vector
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))

import art

# The selection must belong to the same package as the registered operators.
operator = getattr(bpy.types, "DESIGNBLENDER_OT_add_layer_inside", None)
__package__ = operator.__module__.rsplit(".", 2)[0] if operator else "designblender"
designblender = import_module(__package__)
from . import api
from .blender import (fabric_look, fabric_maps, graphic_look, layer_tools, outfit, shape_object,
                      starter_tools, state, store, surface_parts)
from .core import (attachments, document, editing, elastic, fabrics, graphics,
                   lines, puckering, sewing, starters, stitches)
from .core.document import Guide, Placement, Span


def require(reply):
    for message in reply['warnings']:
        print(message, flush=True)
    if not reply['ok']:
        raise RuntimeError("\n".join(p["message"] for p in reply["problems"]))
    return reply['result']


def current():
    return bpy.context.scene.designblender.garment


def mannequin_frame():
    return bpy.context.scene.designblender.body.matrix_world.copy()


def facing():
    front = mannequin_frame().to_quaternion() @ Vector((0, -1, 0))
    # Keep named axes only within the precision of Blender's rotation.
    if abs(front.y) < 5e-7 and abs(front.x) > .999999:
        return "+X" if front.x > 0 else "-X"
    if abs(front.x) < 5e-7 and abs(front.y) > .999999:
        return "+Y" if front.y > 0 else "-Y"
    return (front.x, front.y)


def start(starter, placement, **measurements):
    if placement == "cursor":
        # Draft at one size, then scale the finished cut and its holds together.
        measurements = {**starters.default_measurements(starter), **measurements}
    require(api.new_garment(starter, measurements, placement=placement))
    return store.load(current())


def fleece(g, bend=3.8e-5):
    fabrics.set_fabric(g, g.default_fabric, name="Brushed fleece", color=(.72, .265, .361),
                       density=.31, stretch_warp=1100, stretch_weft=800, shear=75,
                       bend_warp=bend, bend_weft=bend, thickness=.0016,
                       friction=.42, buckling=0.)


def lower_hem(g, piece, length):
    # Keep the seam length where the cloth gathers. The other side is mirrored.
    hem = piece.outline[0]
    for point in (hem.start, hem.end):
        x, y = piece.points[point]
        editing.set_point_position(g, point, (x, y - length))


def trousers(placement="guides"):
    g = start("trousers", placement, waist_girth=.79, hip_girth=1.01, ease=.085, hem_girth=.54)
    g.name = "Balloon trousers"
    g.particle_distance = .022
    fleece(g, bend=.00028)
    # Bow the leg seams at the calf. The starter mirrors each edit.
    front, _, back, _ = g.pieces
    for p in (front, back):
        for index in (1, 5):
            e = p.outline[index]
            sign = 1 if p.points[e.start][0] > 0 else -1
            low, high = (sign * .235, .165), (sign * .045, -.35)
            if p.points[e.start][1] > 0:
                low, high = high, low
            editing.set_handles(g, e.id, low, high)
        lower_hem(g, p, .062)
    waist = [p.outline[3].id for p in g.pieces]
    if placement == "cursor":
        attachments.add_attachment(g, waist, "waist").width = .02
    hems = [p.outline[0].id for p in g.pieces]
    attachments.add_attachment(g, hems, "ankles").width = .012
    elastic.set_edges(g, hems, relaxed=50, strength=10)
    elastic.set_edges(g, waist, relaxed=82, strength=7)
    # Let the cloth grow on the leg, then hold it out with a little pressure.
    elastic.set_pieces(g, [p.id for p in g.pieces], pressure=1.5, shrink_weft=-6, shrink_warp=-10)
    if placement == "cursor":
        editing.scale_garment(g, starter_tools._body_scale(bpy.context))
    return g


def curve(g, edge, start, end):
    editing.set_curved(g, edge.id, True)
    editing.set_handles(g, edge.id, start, end)


def shrug(placement="guides"):
    # Keep the underarm folds clear of the top of the bodice on restart.
    g = start("hooded_jacket", placement, length=.35, band_width=.06, sleeve_length=.48,
              hood_height=.345, hood_depth=.211, cuff_girth=.166,
              armhole_depth=.20, hem_girth=.80, ease=.15, neck_width=.17)
    g.name = "Cat shrug"
    g.particle_distance = .024
    fabrics.set_fabric(g, g.default_fabric, bend_warp=3.8e-5, bend_weft=3.8e-5, color=(.72, .265, .361))
    fabrics.set_fabric(g, g.fabrics[1].id, color=(.57, .19, .27))
    pieces = {p.name: p for p in g.pieces}
    sewing.delete_seams(g, [s.id for s in g.seams if s.zipper])
    editing.delete_pieces(g, [pieces["Hem Band"].id])
    front = pieces["Left Front"]
    center = front.outline[5]
    # Leave short joins at the throat and hem around a wide oval.
    x, y = front.points[center.end]
    editing.set_point_position(g, center.end, (x + .033, y - .07))
    editing.split_edge(g, center.id, .19)
    editing.split_edge(g, front.outline[6].id, .91)
    curve(g, front.outline[6], (.135, .02), (.115, -.012))
    for i in (5, 7):
        sewing.add_seam(g, [Span(front.outline[i].id)], [Span(pieces["Right Front"].outline[i].id)])
    # Cut back the throat and end the hood seam the same distance from center.
    hood = pieces["Left Hood"]
    editing.set_handles(g, hood.outline[3].id, (.041, -.105), (.032, .085))
    point = hood.outline[0].start
    x, y = hood.points[point]
    editing.set_point_position(g, point, (x + .022, y))
    sides = {pieces[side].outline[0].id for side in ("Left Hood", "Right Hood")}
    for seam in g.seams:
        if seam.a[0].edge in sides:
            neck, back = seam.b
            sewing.set_seam_side(g, seam.id, "b", [Span(neck.edge, .83, 0), back])
    # Bow both sides of the center strip over the crown.
    crown = pieces["Center Hood"]
    curve(g, crown.outline[1], (.008, .20), (.038, -.108))
    for p in g.pieces:
        p.layer = 3
        if p.name.endswith("Sleeve"):
            p.shrink_weft = -36
            p.shrink_warp = -27
        if p.name.endswith("Cuff"):
            p.particle_distance = .018
    # Leave the fitted cuffs at the wrists and blouse the sleeves over them.
    lower_hem(g, pieces["Left Sleeve"], .055)
    cuffs = [p.outline[0].id for p in g.pieces if p.name.endswith("Cuff")]
    elastic.set_edges(g, cuffs, relaxed=78, strength=5)
    attachments.add_attachment(g, cuffs, "wrists").width = .022
    if placement == "cursor":
        # The lining still needs room for two fabric layers on small cuts.
        scale = starter_tools._body_scale(bpy.context)
        editing.scale_garment(g, scale)
        for side in ("Left Hood", "Right Hood"):
            place = pieces[side].placement
            x, y, z = place.location
            place.location = (x + math.copysign(max(.024 * scale, .010), x), y, z)
    return g


def new_wrap(name, height, middle, radius, spacing):
    g = document.new_garment(name)
    g.particle_distance = spacing
    fleece(g)
    g.guides.append(Guide(g.new_id("guide"), name, (0, .014, middle - height / 2),
                          (1, 0, 0, 0), height, radius, radius))
    return g


def place_wrap(g, placement):
    context = bpy.context
    if placement == "cursor":
        scale = starter_tools._body_scale(context)
        guide = g.guides[0]
        middle = Vector(guide.location) + Vector((0, 0, guide.length / 2))
        frame = context.scene.cursor.matrix @ Matrix.Translation(-middle * scale)
    else:
        guides, facing_y, _, rigid = starter_tools._try_human_guides(context, "shirt")
        if not guides:
            raise ValueError("Choose a body or use placement='cursor'")
        torso = next(guide for guide in guides if guide.name == "Torso")
        # Grade from the Female torso guide used to cut both wraps. Keep
        # the band, tails and knot together in the same garment frame.
        scale = round(torso.length / .594767435, 6)
        turn = Matrix.Rotation(math.pi, 4, 'Z') if facing_y > 0 else Matrix.Identity(4)
        origin = Vector(torso.location) - turn @ Vector((0, .021313592, .962137147)) * scale
        frame = Matrix.Translation(origin) @ turn
        if rigid:
            frame = Matrix.Translation(rigid[0]) @ Matrix(rigid[1]).to_4x4() @ frame
        # Use the exact object frame when it already matches the fitted one.
        local = mannequin_frame().normalized()
        if np.allclose(frame, local, rtol=0, atol=1e-6):
            frame = local
    shape_object.scale_pattern(g, scale, {g.guides[0].id: np.eye(4)})
    context.scene.designblender.garment = None
    require(api.set_garment_json(document.dumps(g)))
    shape_object.bind_manual_guides(current(), [g.guides[0].id])
    current().matrix_world = frame
    context.view_layer.update()
    return g


def wrap(g, piece, angle, layer):
    guide = g.guides[0]
    piece.placement = Placement(guide=guide.id, around=angle - math.pi / 2, height=guide.length / 2)
    piece.layer = layer


def close_ring(g, pieces):
    for p, q in zip(pieces, pieces[1:] + pieces[:1]):
        sewing.add_seam(g, [Span(p.outline[1].id)], [Span(q.outline[-1].id, 1, 0)])


def topstitch(g, edges):
    stitches.add_stitch(g, [e.id for e in edges], offset=.002, thickness=.0013,
                        color=(.32, .068, .13), length=.0035, gap=.0006)


def corset(placement="guides"):
    g = new_wrap("Princess bodice", .27, 1.31, .144, .017)
    names = ["Center front", "Left princess", "Left side", "Left back",
             "Center back", "Right back", "Right side", "Right princess"]
    heights = [.27, .27, .161, .161, .217, .217, .161, .161, .27]
    for i, name in enumerate(names):
        x = (i - 3.5) * .14
        a, b = heights[i:i + 2]
        p = editing.add_polygon(g, name, [(x - .041, 0), (x + .041, 0),
                                          (x + .051, b), (x - .051, a)])
        curve(g, p.outline[1], (-.013, b * .4), (-.002, -b * .22))
        curve(g, p.outline[3], (.002, -a * .22), (.013, a * .4))
        if i == 1:
            curve(g, p.outline[2], (-.03, .07), (.04, 0))
        if i == 7:
            curve(g, p.outline[2], (-.04, 0), (.03, .07))
        wrap(g, p, i * math.tau / 8, 1)
        p.placement.height = max(a, b) / 2
        p.interfacing = document.Interfacing(1.8, 8)
        topstitch(g, p.outline)
    close_ring(g, g.pieces)
    attachments.add_attachment(g, [g.pieces[i].outline[2].id for i in (0, 4)], "chest")
    return place_wrap(g, placement)


def apply(g):
    require(api.set_garment_json(document.dumps(g)))
    current().name = g.name
    if g.name == "Cat shrug":
        line_hood(g)


def line_hood(g):
    # Rewrap the longer sleeves and cuffs on the starter's fitted guides.
    state.selection.clear()
    state.selection.update(p.id for p in g.pieces)
    if bpy.ops.designblender.reset_placement() != {"FINISHED"}:
        raise RuntimeError("Jacket placement could not be reset")
    state.selection.clear()
    # The Python Console can replace the only viewport. Prepare the same
    # inside layer without depending on an editor or a live selection.
    g = store.load(current())
    hood = [p.id for p in g.pieces if p.name.endswith("Hood")]
    _, mesh, positions, _ = layer_tools._prepare(bpy.context, current(), g, hood, set(), outside=False)
    # The copies already start inside the shell. Use one contact layer
    # so the solver can fold them together at the nape of the neck.
    for p in g.pieces:
        p.layer = 3
    # Roll the lining around the face almost to the neckline.
    face = {p.outline[3].id for p in g.pieces if p.name in ("Left Hood", "Right Hood")}
    for seam in g.seams:
        if seam.a[0].edge in face:
            sewing.set_seam_side(g, seam.id, "a", [Span(seam.a[0].edge, 0, .95)])
            sewing.set_seam_side(g, seam.id, "b", [Span(seam.b[0].edge, 0, .95)])
    # A slightly smaller lining rolls the edge toward the inside.
    lining = [p.id for p in g.pieces if p.name.endswith("Lining")]
    elastic.set_pieces(g, lining, shrink_warp=4, shrink_weft=3)
    store.save(current(), g)
    shape_object.show(current(), mesh, positions)
    state.selection.clear()


def join_to_line(g, front, edge, a, b):
    lines.add_line(g, front.id, editing.to_table(front, [a, b]))
    sewing.add_seam(g, [Span(front.lines[-1].edges[0].id)], [Span(edge.id)])


def sash(placement="guides"):
    # Start clear of the waist folds even without trouser elastic.
    g = new_wrap("Side tie", .09, 1.161, .19, .016)
    fabrics.set_fabric(g, g.default_fabric, bend_warp=1.4e-5, bend_weft=1.4e-5)
    angle = .82
    for i in range(4):
        x = .26 * i
        p = editing.add_polygon(g, f"Sash {i + 1}", [(x - .095, -.045), (x + .095, -.045),
                                                    (x + .084, .045), (x - .084, .045)])
        wrap(g, p, angle + i * math.pi / 2, 2)
        topstitch(g, [p.outline[0], p.outline[2]])
    close_ring(g, g.pieces)
    top = [p.outline[2].id for p in g.pieces]
    elastic.set_edges(g, top, relaxed=93, strength=3)
    attachments.add_attachment(g, top, "waist").width = .014
    front = g.pieces[0]
    turn = Quaternion((0, 0, 1), angle)

    # Start the ties in front of the band so they can fold together
    # without opening a new gap at the stitches.
    def place(p, x, y, z):
        pos = Vector((0, .014, 1.161)) + turn @ Vector((x, y, z))
        p.placement = Placement(location=tuple(pos), rotation=tuple(turn @ Quaternion((1, 0, 0), math.pi / 2)))
        p.layer = front.layer

    for name, x, length in [("Long tail", -.024, .645), ("Short tail", .024, .497)]:
        cx = -.32 if x < 0 else -.2
        p = editing.add_polygon(g, name, [(cx - .032, -length), (cx + .032, -length + .027),
                                          (cx + .021, 0), (cx - .021, 0)])
        place(p, x * 1.6, -.215, -.012 - length / 2)
        join_to_line(g, front, p.outline[2], (x + .021, -.010), (x - .021, -.014))
        topstitch(g, p.outline[:2] + p.outline[-1:])
    # Gather a strip across the tail heads, then loop the tie over its middle.
    bow = editing.add_rectangle(g, "Bow", (-.076, .08), (.076, .158))
    place(bow, 0, -.237, 0)
    bow.particle_distance = .01
    bow.interfacing = document.Interfacing(1.1, 8)
    join_to_line(g, front, bow.outline[1], (.055, -.039), (.061, .039))
    join_to_line(g, front, bow.outline[3], (-.055, .039), (-.061, -.039))
    bow.shrink_warp = -5
    bow.pressure = 5
    puckering.set_puckering(g, [bow.outline[i].id for i in (1, 3)], width=.038, density=60, strength=.8)
    topstitch(g, [bow.outline[0], bow.outline[2]])
    knot = editing.add_rectangle(g, "Knot wrap", (.12, .08), (.174, .17))
    # Keep the loop longer than the gap between the two stitch lines.
    place(knot, 0, -.267, 0)
    knot.particle_distance = .008
    knot.interfacing = document.Interfacing(1.1, 18)
    knot.shrink_warp = -22
    curve(g, knot.outline[1], (.016, .03), (.016, -.03))
    curve(g, knot.outline[3], (-.016, -.03), (-.016, .03))
    join_to_line(g, bow, knot.outline[0], (-.018, -.031), (.036, -.031))
    join_to_line(g, bow, knot.outline[2], (.018, .031), (-.036, .031))
    topstitch(g, [knot.outline[1], knot.outline[3]])
    return place_wrap(g, placement)


def decorate(paths):
    root = current()
    g = store.load(root)
    pieces = {p.name: p for p in g.pieces}

    def print_on(name, kind, x, y, size, degrees=0):
        image = fabric_look.open_image(str(paths[kind]))
        key = graphic_look.link_image(root, g, image)
        item = graphics.add_graphic(g, pieces[name].id, key, kind.title())
        graphics.set_graphic(g, item.id, position=(x, y), rotation=math.radians(degrees),
                             width=size, height=size)

    if "Front Left" in pieces:
        puckering.set_puckering(g, [p.outline[3].id for p in g.pieces], width=.185, density=28, strength=1)
        print_on("Front Left", "peek", -.142, .06, .215, -38)
        print_on("Front Right", "peek", .043, -.31, .154, 13)
        for x, y, angle in ((.021, -.02, 17), (.069, -.116, -14), (-.022, -.143, -19)):
            print_on("Front Right", "paw", x, y, .056, angle)
    if "Center front" in pieces:
        print_on("Center front", "cat", .022, .109, .048, -8)
    if "Long tail" in pieces:
        for i in range(3):
            print_on("Long tail", "paw", .006 * (-1)**i, -.22 + .058 * i, .034, (-1)**i * 18)
    if "Left Sleeve" in pieces:
        # Keep the cats above the elbow folds, between the paws.
        print_on("Left Sleeve", "cat", -.097, .067, .08, 10)
        print_on("Left Sleeve", "paw", -.092, 0, .046, -14)
        print_on("Left Sleeve", "paw", -.09, .14, .046, 18)
        print_on("Right Sleeve", "cat", .094, .077, .081, -10)
        print_on("Right Sleeve", "paw", .094, .008, .048, 14)
        print_on("Right Sleeve", "paw", .09, .150, .048, -18)
        print_on("Left Hood", "paw", -.038, .014, .051, -16)
        print_on("Right Hood", "paw", .038, .014, .051, 16)

    store.save(root, g)
    for f in g.fabrics:
        mat = fabric_look.ensure(root, f)
        prefix = "rib_" if f.name.startswith("Rib Knit") else ""
        for slot in ("texture", "normal", "roughness"):
            image = fabric_look.open_image(str(paths[prefix + slot]), data=slot != "texture")
            fabric_maps.set_image(mat, slot, image)
        fabric_look.set_width(mat, .072)
        fabric_maps.strength(mat, "normal").default_value = .45


def studio(folder, samples=24):
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 3
    scene.render.resolution_x = scene.render.resolution_y = 800
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.view_settings.view_transform = 'Standard'
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.color = (.34, .32, .31)

    def matte(name, color, glow=0):
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = (*color, 1)
        shader = mat.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = (*color, 1)
        shader.inputs["Roughness"].default_value = .88
        shader.inputs["Emission Color"].default_value = (1, .98, .97, 1)
        shader.inputs["Emission Strength"].default_value = glow
        return mat

    porcelain = matte("Porcelain", (.43, .395, .38))
    body = scene.designblender.body
    body.data.materials.clear()
    body.data.materials.append(porcelain)
    frame = mannequin_frame()
    bpy.ops.mesh.primitive_plane_add(size=140, location=frame @ Vector((0, 0, -.001)))
    floor = bpy.context.object
    floor.name = "Studio floor"
    floor.hide_set(True)
    ground = matte("Paper", (.19, .19, .19), .71)
    floor.visible_diffuse = floor.visible_glossy = False
    floor.data.materials.append(ground)
    target = frame @ Vector((0, 0, .95))

    def aim(data, position):
        obj = bpy.data.objects.new(data.name, data)
        scene.collection.objects.link(obj)
        obj.location = frame @ Vector(position)
        obj.rotation_euler = (target - obj.location).to_track_quat('-Z', 'Y').to_euler()
        obj.hide_set(True)
        return obj

    lamps = []
    for name, pos, watts, size in (("Key", (-2, -3, 3.6), 170, 2.5),
                                    ("Fill", (3, -1, 2.2), 95, 2),
                                    ("Rim", (.9, 2.4, 3.2), 180, 2)):
        lamp = bpy.data.lights.new(name, 'AREA')
        lamp.energy, lamp.size = watts, size
        lamps.append((aim(lamp, pos), Vector(pos)))

    for name, pos in (("back", (0, 5, 1.2)), ("side", (5, 0, 1.2)), ("front", (0, -5, 1.2))):
        turn = Quaternion((0, 0, 1), math.atan2(pos[0], -pos[1]))
        for lamp, point in lamps:
            lamp.location = frame @ (turn @ point)
            lamp.rotation_euler = (target - lamp.location).to_track_quat('-Z', 'Y').to_euler()
        camera = bpy.data.cameras.new(name)
        camera.type = 'ORTHO'
        camera.ortho_scale = 2.05 * frame.to_scale().z
        scene.camera = aim(camera, pos)
        scene.render.filepath = str(folder / (name + ".png"))
        bpy.ops.render.render(write_still=True)


def drape(g, images, quality="Normal", *, ignore=()):
    print(f"Sewing {g.name}", flush=True)
    apply(g)
    for other in store.roots(bpy.context.scene):
        if other != current():
            outfit.choose(current(), other, "IGNORE" if other in ignore else "STILL")
    decorate(images)
    run = require(api.simulate(quality))
    print(f"{g.name} settled in {run['steps']} steps", flush=True)
    return current()


def export(root, path):
    bpy.context.scene.designblender.garment = root
    reply = api.export_sansar(path, facing=facing())
    result = require(reply)
    if reply["warnings"]:
        raise RuntimeError(f"Check the artwork in {path.name} before importing it")
    print(f"{path.name} has {result['particles']} particles", flush=True)


def save_scene(path):
    def replace_path(owner, key, value):
        # Blender saves the whole field, even bytes past the new path.
        previous = getattr(owner, key)
        size = len(previous if isinstance(previous, bytes) else previous.encode())
        setattr(owner, key, value[:1] * size)
        setattr(owner, key, value)

    scene = bpy.context.scene
    replace_path(scene.render, "filepath", "//renders/")
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == 'FILE_BROWSER' and space.params:
                    replace_path(space.params, "directory", b'//')
    # The appended mannequin also remembers the library it came from.
    for item in bpy.data.user_map():
        if item.library_weak_reference:
            replace_path(item.library_weak_reference, "filepath", "//mannequins.blend")
    # Packed files keep a separate copy of the original image path.
    bpy.ops.file.pack_all()
    for image in bpy.data.images:
        if image.filepath and image.packed_file:
            replace_path(image, "filepath_raw", "//" + Path(image.filepath).name)
            for packed in image.packed_files:
                replace_path(packed, "filepath", image.filepath)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), relative_remap=False)


def wear_together(roots):
    outfit.order(roots)
    for root in roots:
        for other in roots:
            if other != root:
                outfit.choose(root, other, 'STILL')


def check_saved_outfit(path):
    # A static check cannot tell whether the solver can restart the layers.
    # Leave the exported pose untouched on disk.
    bpy.ops.wm.open_mainfile(filepath=str(path))
    scene = bpy.context.scene
    scene.designblender.garment = bpy.data.objects["Side tie"]
    worn = [(root.name, mode) for root, mode in outfit.choices(scene, current())]
    if worn != [("Balloon trousers", "STILL"), ("Princess bodice", "STILL"),
                ("Side tie", "SIMULATE"), ("Cat shrug", "STILL")]:
        raise RuntimeError("Check the saved outfit order and Keep Still settings")
    run = require(api.simulate("Normal"))
    require(api.check())
    print(f"Side tie settled again in {run['steps']} steps", flush=True)

    # Save a short stop separately to catch folds that fail on the next start.
    bpy.ops.wm.open_mainfile(filepath=str(path))
    bpy.context.scene.designblender.garment = bpy.data.objects["Cat shrug"]
    with tempfile.TemporaryDirectory() as directory:
        stopped = str(Path(directory) / "stopped.blend")
        for attempt in range(2):
            if attempt:
                bpy.ops.wm.open_mainfile(filepath=stopped)
            reply = api.simulate("Normal", max_steps=2)
            if not reply["result"] or reply["result"]["state"] != "step_limit":
                require(reply)
            require(api.check())
            if not attempt:
                bpy.ops.wm.save_as_mainfile(filepath=stopped, relative_remap=False)
    print("Cat shrug restarted before and after saving a short stop", flush=True)


def remove_pressure_and_elastic(g):
    g.elastics.clear()
    for piece in g.pieces:
        piece.pressure = 0


def build(folder, *, sansar_preview=False):
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError(f"Choose an empty output directory. {folder} already contains files.")
    require(api.use_body(mannequin="female"))
    images = art.make(folder)
    garments = {}
    for make in (trousers, corset, sash, shrug):
        g = make()
        if sansar_preview:
            remove_pressure_and_elastic(g)
        # In the loose preview sew the shrug over just the bodice.
        # Check the finished drape with all four garments present.
        ignore = (garments["trousers"], garments["sash"]) if sansar_preview and make is shrug else ()
        garments[make.__name__] = drape(g, images, ignore=ignore)

    # Include all three other garments when checking each drape.
    wear_together(garments.values())
    for i, (name, root) in enumerate(garments.items(), 1):
        if sansar_preview:
            bpy.context.scene.designblender.garment = root
            require(api.check())
        else:
            export(root, folder / f"{i:02d}-{name}.glb")
        surface_parts.refresh(root)

    studio(folder)
    if sansar_preview:
        return

    # Open the saved scene facing the printed side.
    for area in bpy.context.screen.areas:
        if area.type == 'VIEW_3D':
            view = area.spaces.active
            view.overlay.show_overlays = False
            view.shading.type = 'MATERIAL'
            view.region_3d.view_perspective = 'ORTHO'
            frame = mannequin_frame()
            view.region_3d.view_location = frame @ Vector((0, 0, .95))
            view.region_3d.view_rotation = frame.to_quaternion() @ Quaternion((1, 0, 0), math.pi / 2)
            view.region_3d.view_distance = 3.1 * frame.to_scale().z
    path = folder / "cat-lounge-set.blend"
    save_scene(path)
    check_saved_outfit(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sansar-preview", action="store_true",
                        help="Drape and render without pressure or elastic. Skip the scene and GLBs.")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    started = time.monotonic()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not operator:
        designblender.register()
    try:
        build(args.output.expanduser().resolve(), sansar_preview=args.sansar_preview)
        print(f"Built the set in {time.monotonic() - started:.1f} seconds")
    finally:
        if not operator:
            designblender.unregister()
