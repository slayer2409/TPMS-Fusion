"""Run outside Fusion:  python -m pytest tests  (from the TPMSDesigner folder)."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import tpms_core as tc                     # noqa: E402
from stl_writer import write_binary_stl    # noqa: E402


def cylinder_triangles(r=10.0, h=20.0, n=48):
    """Closed cylinder mesh (mm), standing on z = 0."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
    tris = []
    for i in range(n):
        p, q = ring[i], ring[(i + 1) % n]
        b0, b1, t0, t1 = [*p, 0], [*q, 0], [*p, h], [*q, h]
        tris += [[b0, b1, t1], [b0, t1, t0], [[0, 0, 0], b1, b0], [[0, 0, h], t0, t1]]
    return np.array(tris, dtype=float)


def edges_are_shared_twice(faces):
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return bool(np.all(counts == 2))


def test_density_rises_with_threshold():
    g = tc.SURFACES["Gyroid"]
    d = [tc.relative_density(g, "sheet", t) for t in (0.2, 0.5, 0.8)]
    assert d[0] < d[1] < d[2]


def test_solver_hits_target_density():
    for name in tc.SURFACES:
        s = tc.SURFACES[name]
        for kind in ("sheet", "network"):
            t = tc.solve_threshold(s, kind, 0.30)
            assert abs(tc.relative_density(s, kind, t) - 0.30) < 0.01, (name, kind)


def test_custom_equation_matches_builtin():
    custom = tc.custom_surface("sin(x)*cos(y) + sin(y)*cos(z) + sin(z)*cos(x)")
    a = tc.unit_cell_values(custom, 16)
    b = tc.unit_cell_values(tc.SURFACES["Gyroid"], 16)
    assert np.allclose(a, b)


def test_custom_equation_rejects_code():
    try:
        tc.custom_surface("__import__('os').system('echo hi')")
    except ValueError:
        return
    raise AssertionError("unsafe expression was accepted")


def test_clipped_lattice_is_watertight_and_inside_body():
    tris = cylinder_triangles()
    g = tc.SURFACES["Gyroid"]
    t = tc.solve_threshold(g, "sheet", 0.25)
    verts, faces = tc.lattice_mesh(g, "sheet", t, 5.0, (-10, -10, 0), (10, 10, 20),
                                   voxels_per_cell=16, tri_vertices=tris)
    assert len(faces) > 1000
    assert edges_are_shared_twice(faces)
    r = np.hypot(verts[:, 0], verts[:, 1])
    assert r.max() < 10.6 and verts[:, 2].min() > -0.6 and verts[:, 2].max() < 20.6
    with tempfile.TemporaryDirectory() as d:
        n = write_binary_stl(os.path.join(d, "lattice.stl"), verts, faces)
        assert os.path.getsize(os.path.join(d, "lattice.stl")) == 84 + 50 * n
