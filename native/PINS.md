# Cloth pins (issue #78)

Pins and fastened buttons reuse the solver's soft grab/band springs. A grip
covers triangles intersecting its flat-frame radius; all three corners share
their area, even when a coarse triangle contains the whole grip. The total
area is capped at the disk's area. There is never a single-vertex fallback.
The coefficient is **300,000,000 N/m³**, or **94,248 N/m** for a 10 mm radius.
The band coefficient alone let opposing pins slip 13 mm during Fit; this
stronger grip keeps them within 5 mm at the stretch limit.

Overlapping and welded contributions add by force and weighted target. The
adapter increases the spring normalization so these remain soft, damps their
motion, and leaves frozen cloth and a hand grab in charge. Every movement
still passes the existing body and cloth contact checks. Pins cannot pull
cloth through a body. No new solver constraint or iteration count is added.

A space pin preserves the starting patch's offsets around its held point.
A missing target uses the starting cloth and stays missing in the document.
Body pins find the nearest selected body surface at each start, with cloth
clearance; no body axis or gravity direction chooses the surface. Without a
body they hold in space and the designer gets one warning. Disabled, frozen
and off-piece pins have no force; an invalid pin warns with its piece's name.

A fastened button reads both barycentric cloth points each step and pulls
their patches together, leaving half of each fabric's thickness plus 1 mm.
Both sides have equal total stiffness; a frozen side supplies the reaction.
Targets refresh before each parallel color, so shared falling motion is not
held or damped. The existing cloth translation pass joins buttoned pieces and
excludes their internal spring stiffness, while retaining real pin targets.
The optional hook leaves ordinary steps alone. Unfastened buttons supply no
spring. The existing 3 cm hardware drawing rule is unchanged.

The 3D tools use the displayed cloth surface, including the finished mesh.
Marks show S for space and B for body. Before simulation they show a stored
target; during simulation they follow the cloth. P during a hand drag adds a
20 mm grip. Dragging a mark moves its target; Alt-click removes it. Running
edits go to the solver thread without writing Blender undo snapshots. Stop
saves them with the drape in one undo step. Fit keeps targets in scene space
when saving the resized pattern. Applying size already preserves them;
`scale_garment` alone continues to scale targets with placements.

Sansar export includes enabled pins on active cloth as space pins or body
attachments. C ABI 10 adds replacement pin springs and pre-start button
springs. With neither, the new path changes no solver state.

## Measurements

Blender 5.3.1, macOS arm64, one solver thread. `tests/measure_pins.py` writes
`build/pins.json`. Each gravity case hangs a 120 × 250 mm panel with density
chosen to weigh 1 kg, from one 10 mm grip for 240 steps (2 seconds).

| Particle distance | Points | Final pin slip |
|---|---:|---:|
| 5 mm | 1,408 | 0.0074 mm |
| 10 mm | 358 | 0.0090 mm |
| 20 mm | 95 | 0.0291 mm |

A four-pin sleeve with 8 cm excess circumference fits around a horizontal
elliptical cylinder: 320 points, 480 steps, final Fit **85.74%**. Sixteen
samples have **0 inside points and 0 crossings**; minimum clearance is
**2.500 mm**. A separate opposing-pin test reaches Fit's stretch limit.

For step cost, 358 points stay flat with gravity off. Variants alternate in
one process, discard 30 steps and measure 120 steps with process CPU time:
**0 / 5 / 50 pins: 0.938 / 0.937 / 0.972 ms median** (1.132 / 1.146 / 1.150 ms
mean). This isolates spring cost from different resulting drapes. Fall and
body-contact cases without pins/buttons match local main (`f03979c`) bitwise
at all **180 paired steps each**, using its adapter linked to unchanged solver
objects in `build/pins-main.dylib`.

Regressions cover gravity, Fit, contacts, button release, frozen cloth,
welding, hand priority, target frames and export. UI tests send P, mouse
drags and Alt-clicks and check one-step drape undo/redo. Layers, pressure,
Pattern Editor pin tools, moving bodies, other platforms and long-term wear
are outside this change.
