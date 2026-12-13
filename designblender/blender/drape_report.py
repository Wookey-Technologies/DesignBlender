# SPDX-License-Identifier: Apache-2.0
"""Explain a stopped drape using its last complete pose and authored seams."""

import re

import numpy as np

from ..core import document
from ..core.seam_gaps import MAX_SEAM_GAP, StallHistory
from ..solver import sewing

# The runner carries solver errors as text. Read the reported numbers in
# scene units, including the scaled limits for very small garments.
_NUMBER = r'\d+(?:\.\d+)?(?:e[+-]?\d+)?'
_SMALL = re.compile(r'A (cloth|pattern|body) triangle is too small\. Each needs at least (' + _NUMBER + r') mm²')


def _measurements(run):
    for member in run.members:
        display = member.sewing
        before = display.measure.measure(run.limit.before[member.region])
        yield member.root, member.garment, display.measure.seams, before, display.gaps
    # A Keep Still seam can block the whole outfit, but has no live display.
    for obstacle in run.obstacles:
        data = obstacle.data
        if data.seams:
            measure = sewing.seam_gaps(data, data.seam_info, range(len(data.seams)))
            gaps = measure.measure(data.positions, MAX_SEAM_GAP * data.working_unit(), sewing=True)
            yield obstacle.root, document.loads(obstacle.saved), measure.seams, gaps, gaps


def _seams(run):
    rows, locations = [], {}
    for root, garment, ids, before, gaps in _measurements(run):
        owners = garment.edge_owners()
        seams = {s.id: s for s in garment.seams}
        for i, sid in enumerate(ids):
            seam = seams[sid]
            edges = [s.edge for s in seam.a + seam.b]
            pieces = {owners[e][0].id: owners[e][0].name for e in edges}
            location = dict(garment=root, seam=sid, name=' and '.join(pieces.values()),
                            pieces=list(pieces), edges=edges)
            locations[root, sid] = location
            if not gaps.open[i]:
                continue
            # As in StallHistory, a stuck point can hide movement elsewhere.
            closing = None
            if run.runner.steps:
                motion = 1 - StallHistory.MOTION
                if gaps.maxima[i] < before.maxima[i] * motion or gaps.means[i] < before.means[i] * motion:
                    closing = True
                elif run.runner.steps >= run.runner.substeps:
                    closing = False
            rows.append(dict(location, gap_mm=float(gaps.maxima[i]) * 1000, closing=closing))
    return sorted(rows, key=lambda row: -row['gap_mm']), locations


def _small_faces(run, values):
    """Only a refused start still has the exact mesh the solver rejected."""
    pieces = {}
    for member in run.members:
        data, mesh = member.data, member.mesh_data
        if values['surface'] == 'cloth':
            a, b, c = data.positions[data.triangles].transpose(1, 0, 2)
            areas = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        else:
            a, b, c = data.metric.transpose(1, 0, 2)
            areas = np.abs(np.linalg.det(np.stack((b - a, c - a), axis=1)))
        areas *= 5e5  # twice the area in m² to area in mm²
        small = areas < values['min_area_mm2']
        if small.any():
            values['area_mm2'] = min(float(areas.min()), values.get('area_mm2', np.inf))
            for index in np.unique(mesh.vertex_piece[data.triangles[small, 0]]):
                pid = mesh.pieces[index]
                pieces[pid] = member.garment.piece(pid).name
    if pieces:
        values['triangle_pieces'] = pieces
    return list(pieces)


def _timeout(values):
    message = (f"Simulation timed out at step {values['steps']} "
               f"({values['elapsed_s']:.4g} s elapsed, limit {values['timeout_s']:g} s). ")
    if values['sewing_finished']:
        return message + "Sewing finished."
    count = values['open_seams']
    if not count:
        return message + "Sewing unfinished. No open gaps measured."
    worst = values['seam_gaps'][0]
    trend = {True: 'closing', False: 'no recent progress', None: 'too early to tell if closing'}
    return (message + f"{count} seam{'s' if count != 1 else ''} open. "
            f"Largest gap on {worst['garment']}, {worst['name']} ({worst['seam']}) "
            f"is {worst['gap_mm']:.4g} mm, {trend[worst['closing']]}.")


def problem(run, status, error, elapsed, timeout_s):
    rows, locations = _seams(run)
    values = dict(steps=run.runner.steps, open_seams=len(rows), seam_gaps=rows,
                  sewing_finished=not rows and run.limit.joined is not False,
                  max_gap_mm=rows[0]['gap_mm'] if rows else 0.)
    code, message = status, error
    located, pieces = rows, []
    if status == 'timeout':
        values.update(elapsed_s=elapsed, timeout_s=timeout_s)
        message = _timeout(values)
    elif status == 'step_limit':
        values['max_steps'] = run.limit.max_steps
    elif refusal := getattr(run, 'refusal', None):
        return dict(code=code, message=f"{error} {refusal['message']}", pieces=refusal['pieces'], values=values)
    elif small := _SMALL.search(error):
        code = 'triangle_too_small'
        values.update(surface=small[1], min_area_mm2=float(small[2]))
        if status == 'refused' and values['surface'] != 'body':
            pieces = _small_faces(run, values)
    else:
        for info in run.combined.seam_info:
            if not error.startswith(info.stop_prefix):
                continue
            code = 'seam_stalled'
            sid = info.display_id or info.id
            owner = getattr(run, 'seam_owners', {}).get(info.stop_prefix, run.root)
            located = [locations[owner, sid]]
            values['garment'] = owner
            # A stall is detected inside the next step, before the runner
            # publishes it. Keep the solver's gap even if the pose differs.
            if gap := re.match(_NUMBER, error.removeprefix(info.stop_prefix)):
                values['gap_mm'] = float(gap[0])
            break
    if not pieces:
        pieces = list(dict.fromkeys(p for row in located for p in row['pieces']))
    return dict(code=code, message=message, values=values,
                seams=[row['seam'] for row in located],
                pieces=pieces,
                edges=list(dict.fromkeys(e for row in located for e in row['edges'])))
