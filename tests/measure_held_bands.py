# SPDX-License-Identifier: Apache-2.0
"""Six-second fits with one solver thread and process CPU time; male OBJ in build/."""

import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from designblender import solver
from designblender.blender import drape_record
from designblender.solver import sansar_clothfit
from designblender.core import checks, measure as geometry
from mathutils.bvhtree import BVHTree
from held_bands import STEP, advance, skirt


def male_body():
    positions, faces = [], []
    for line in (ROOT / "build/male_body_collision.obj").read_text().splitlines():
        parts = line.split()
        if parts and parts[0] == "v":
            positions.append(list(map(float, parts[1:4])))
        elif parts and parts[0] == "f":
            ids = [int(p.split("/")[0]) - 1 for p in parts[1:]]
            faces.extend((ids[0], ids[i], ids[i+1]) for i in range(1, len(ids)-1))
    return solver.Body(np.array(positions), np.array(faces))


def body_distances(body):
    vertices, triangles = body.positions, body.triangles
    tree = BVHTree.FromPolygons(vertices.tolist(), triangles.tolist(), all_triangles=True)
    face_n, edge_n, vertex_n, edges, *_ = checks._body_normals(vertices, triangles)

    def sample(points):
        nearest = np.array([tree.find_nearest(p)[2] for p in points])
        a, b, c = (vertices[triangles[nearest, k]] for k in range(3))
        closest, features = geometry.tri_closest_features(points, a, b, c)
        normals = face_n[nearest].copy()
        on_vertex, on_edge = features < 3, (features >= 3) & (features < 6)
        normals[on_vertex] = vertex_n[triangles[nearest[on_vertex], features[on_vertex]]]
        normals[on_edge] = edge_n[edges[nearest[on_edge], features[on_edge] - 3]]
        delta = points - closest
        return np.linalg.norm(delta, axis=1) * np.where(np.einsum("ij,ij->i", delta, normals) < 0, -1, 1)

    return sample


def measure(distance, ease, fabric, body):
    g, mesh, data, body = skirt(distance, ease, fabric, body)
    hold, = data.holds
    waist = np.unique(np.concatenate([mesh.edge_vertices[p.outline[2].id] for p in g.pieces]))
    sim = solver.backend().start(data, [body])
    height = []
    distances = body_distances(body)
    began = time.process_time()
    try:
        for frame in range(13):
            step_ms = None
            if frame:
                start = time.process_time()
                advance(sim, 60)
                step_ms = (time.process_time() - start) / 60 * 1000
            p = sim.positions()
            gaps = distances(p)
            height.append(dict(seconds=frame/2, mean_m=float(p[hold.vertices, 2].mean()),
                               waist_m=float(p[waist, 2].mean()),
                               step_ms=step_ms,
                               sag_mm=float(np.mean(hold.reference[:, 2] - p[hold.vertices, 2]) * 1000),
                               worst_sag_mm=float(np.max(hold.reference[:, 2] - p[hold.vertices, 2]) * 1000),
                               inside=int(np.count_nonzero(gaps < 0)), clearance_mm=float(gaps.min()*1000)))
        positions = sim.positions()
        sewn = sim.sewn()
    finally:
        sim.close()
    inside = checks.check_body_penetration(body.positions, body.triangles, positions)
    result = dict(distance_mm=distance*1000, ease_cm=ease*100, fabric=fabric, points=len(mesh.rest),
                  sewn=sewn, height=height, inside=inside.count,
                  clearance_mm=drape_record.clearance(body, positions)*1000,
                  elapsed_s=time.process_time()-began)
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    library = sansar_clothfit._load()
    create = library.dbs_create
    library.dbs_create = lambda _: create(1)
    body = male_body()
    results = []
    for fabric in ("Silk Satin", "Cotton Poplin", "Denim"):
        for distance in (.02, .01):
            for ease in (0, .03, .06):
                result = measure(distance, ease, fabric, body)
                assert result["sewn"], "reference skirt did not close"
                assert result["height"][-1]["sag_mm"] < 5, "reference band sagged more than 5 mm"
                assert result["inside"] == 0 and all(h["inside"] == 0 for h in result["height"]), "cloth entered the body"
                results.append(result)
                (ROOT / "build/held-bands.json").write_text(json.dumps(results, indent=2) + "\n")
    for distance in (.006, .004):
        result = measure(distance, .03, "Denim", body)
        assert result["sewn"], "fine skirt did not close"
        assert result["height"][-1]["sag_mm"] < 5, "fine band mean sag exceeded 5 mm"
        assert result["height"][-1]["worst_sag_mm"] < 10, "fine band point sag exceeded 10 mm"
        assert result["inside"] == 0 and all(h["inside"] == 0 for h in result["height"]), "cloth entered the body"
        results.append(result)
        (ROOT / "build/held-bands.json").write_text(json.dumps(results, indent=2) + "\n")
