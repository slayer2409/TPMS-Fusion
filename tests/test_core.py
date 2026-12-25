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


def test_too_large_grid_gives_a_usable_hint():
    bmin, bmax = (0, 0, 0), (93, 62, 76)            # size of the part that hit the limit
    try:
        tc.lattice_mesh(tc.SURFACES["Gyroid"], "sheet", 0.4, 6.0, bmin, bmax,
                        voxels_per_cell=40)
    except tc.GridTooLarge as exc:
        fit = tc.max_voxels_per_cell(bmin, bmax, 6.0)
        assert f"to {fit} or less" in str(exc)
        _, counts = tc.grid_shape(bmin, bmax, 6.0, fit)
        assert np.prod(counts) <= tc.MAX_VOXELS
        return
    raise AssertionError("expected GridTooLarge")


def test_test_block_is_watertight_with_plates():
    g = tc.SURFACES["Gyroid"]
    t = tc.solve_threshold(g, "sheet", 0.2)
    verts, faces, info = tc.test_block_mesh(g, "sheet", t, 10.0, n_cells=2, plate_mm=1.0,
                                            voxels_per_cell=12)
    assert edges_are_shared_twice(faces)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    assert np.allclose(lo, [0, 0, -1], atol=0.3) and np.allclose(hi, [20, 20, 21], atol=0.3)
    assert info["area_mm2"] == 400 and info["lattice_height_mm"] == 20


def test_fit_recovers_known_power_law(tmp_path):
    import csv
    import json
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    E_s, C, n, area, H, plate = 3000.0, 0.31, 1.65, 900.0, 30.0, 1.0
    rows = []
    for d in (0.10, 0.15, 0.20, 0.30, 0.40):
        E_star = C * E_s * d ** n
        disp = 0.30                                     # 1% strain on the lattice
        force = E_star * (disp / H) * area              # lattice alone
        stress = force / area
        disp_total = disp + 2 * plate * stress / E_s    # plus the plates' share
        rows.append({"sample": f"G_{d}", "topology": "Gyroid", "kind": "sheet",
                     "actual_density": d, "area_mm2": area, "lattice_height_mm": H,
                     "plate_mm": plate, "displacement_mm": disp_total, "reaction_force_N": -force})
    res = tmp_path / "results.csv"
    with open(res, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out = tmp_path / "properties.json"
    subprocess.run([sys.executable, os.path.join(root, "fit_properties.py"), "--results", str(res),
                    "--out", str(out), "--plot", str(tmp_path / "fits.png")], check=True,
                   capture_output=True)
    fit = json.loads(out.read_text())["materials"]["PLA"]["fits"]["Gyroid|sheet"]
    assert abs(fit["C"] - C) < 1e-3 and abs(fit["n"] - n) < 1e-3 and fit["r2"] > 0.9999
    assert abs(tc.density_for_stiffness(C * E_s * 0.25 ** n, E_s, C, n) - 0.25) < 1e-9


def test_meshes_face_outward_and_hold_their_density():
    g = tc.SURFACES["Gyroid"]
    t = tc.solve_threshold(g, "sheet", 0.25)
    verts, faces = tc.lattice_mesh(g, "sheet", t, 5.0, (-10, -10, 0), (10, 10, 20),
                                   voxels_per_cell=24, tri_vertices=cylinder_triangles())
    expected = 0.25 * np.pi * 10 ** 2 * 20
    assert abs(tc.mesh_volume(verts, faces) / expected - 1) < 0.05     # positive = outward
    for name in ("Gyroid", "Diamond"):
        s = tc.SURFACES[name]
        t = tc.solve_threshold(s, "sheet", 0.15)
        _, _, info = tc.test_block_checked(s, "sheet", t, 0.15, 10.0, n_cells=2)
        assert info["mesh_loss"] <= 0.03 and abs(info["density_error"]) < 0.05, (name, info)
        # the same block at a coarse fixed resolution really does lose material
        v, f, _ = tc.test_block_mesh(s, "sheet", t, 10.0, n_cells=2, voxels_per_cell=12)
        assert tc.mesh_volume(v, f) - 2 * 400 < 0.9 * 0.15 * 20 ** 3


def test_fea_solid_and_plates_are_exact():
    import fea_homogenize as fh
    solid = fh.homogenize(np.ones((6, 6, 6)), nu=0.3)
    assert np.allclose(solid["E"], 1.0, atol=1e-6)
    assert np.allclose(solid["G"], 1 / (2 * 1.3), atol=1e-6)
    frac = np.zeros((12, 12, 12))
    frac[:5] = 1.0                                   # plates normal to x, 5/12 solid
    plates = fh.homogenize(frac)
    assert abs(plates["E"][2] - 5 / 12) < 1e-5 and plates["E"][0] < 1e-5


def test_fea_cubic_shortcut_matches_full():
    import fea_homogenize as fh
    s = tc.SURFACES["Diamond"]
    t = tc.solve_threshold(s, "sheet", 0.3)
    full = fh.cell_stiffness(s, "sheet", t, res=20)
    cubic = fh.cell_stiffness(s, "sheet", t, res=20, cubic=True)
    assert abs(cubic["E_mean"] / full["E_mean"] - 1) < 1e-4
    assert abs(cubic["zener"] / full["zener"] - 1) < 1e-4


def test_stiffness_target_to_density(tmp_path):
    import json
    import properties_model as pm
    store = {"materials": {"PLA": {"E_MPa": 3000, "fits": {"Gyroid|sheet": {
        "C": 0.5624, "n": 1.282, "r2": 0.998, "density_min": 0.147, "density_max": 0.40}}}}}
    path = tmp_path / "properties.json"
    path.write_text(json.dumps(store))
    store = pm.load(str(path))
    assert pm.materials_with_fits(store) == ["PLA"]
    target = 0.5624 * 3000 * 0.25 ** 1.282                      # E* at 25% density
    d, fit, warn = pm.density_for_target(store, "PLA", "Gyroid", "sheet", target)
    assert abs(d - 0.25) < 1e-9 and fit["n"] == 1.282 and warn == []
    d, _, warn = pm.density_for_target(store, "PLA", "Gyroid", "sheet", 1200.0)
    assert d is not None and d > 0.40 and "Outside tested range" in warn[0]
    d, _, warn = pm.density_for_target(store, "PLA", "Primitive", "sheet", 300.0)
    assert d is None and "No fit for Primitive sheet" in warn[0]
    # the PLA fit is reused for steel: only Es changes
    E_steel = pm.to_mpa(210000000.0, "Kilopascal")           # as Fusion reports Steel
    assert E_steel == 210000.0 and pm.format_modulus(E_steel) == "210 GPa"
    target = 0.5624 * E_steel * 0.25 ** 1.282
    d, fit, src, warn = pm.density_for_target_es(store, "Gyroid", "sheet", target, E_steel)
    assert abs(d - 0.25) < 1e-9 and src == "PLA" and warn == []
    assert abs(pm.to_g_cm3(7850.0, "KilogramPerCubicMeter") - 7.85) < 1e-12
    try:
        pm.to_mpa(1.0, "Furlongs")
        raise AssertionError("unknown units accepted")
    except pm.UnknownUnits:
        pass
    assert pm.load(str(tmp_path / "missing.json")) == {"materials": {}}


def test_connectivity_limits():
    err, warn = tc.connectivity_check("Primitive", "network", 0.15)
    assert err and "falls apart" in err and warn is None
    err, warn = tc.connectivity_check("Primitive", "network", 0.23)
    assert err is None and "Close to" in warn
    assert tc.connectivity_check("Primitive", "network", 0.30) == (None, None)
    assert tc.connectivity_check("Primitive", "sheet", 0.05) == (None, None)
    assert tc.default_densities("Gyroid", "sheet") == [0.15, 0.20, 0.25, 0.30, 0.40]
    neo = tc.default_densities("Neovius", "network")
    assert min(neo) >= 0.334 + tc.CONNECTIVITY_MARGIN - 1e-9 and len(neo) == 5


def test_fit_keeps_earlier_fits_and_samples_append(tmp_path):
    import csv
    import json
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = tmp_path / "properties.json"
    out.write_text(json.dumps({"materials": {"PLA": {"E_MPa": 3000, "fits": {
        "Gyroid|sheet": {"C": 0.56, "n": 1.28, "r2": 1, "density_min": .15, "density_max": .4}}}}}))
    res = tmp_path / "results.csv"
    rows = [{"sample": f"P{d}", "topology": "Primitive", "kind": "sheet", "fea_density": d,
             "fea_E_rel": 0.4 * d ** 1.5} for d in (0.2, 0.3, 0.4)]
    rows.append({"sample": "broken", "topology": "Primitive", "kind": "sheet",
                 "fea_density": 0.1, "fea_E_rel": 1e-7})          # fell apart: must be skipped
    with open(res, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log = subprocess.run([sys.executable, os.path.join(root, "fit_properties.py"), "--results",
                          str(res), "--out", str(out), "--plot", str(tmp_path / "f.png")],
                         check=True, capture_output=True, text=True).stdout
    fits = json.loads(out.read_text())["materials"]["PLA"]["fits"]
    assert set(fits) == {"Gyroid|sheet", "Primitive|sheet"} and "skipping broken" in log
    assert abs(fits["Primitive|sheet"]["n"] - 1.5) < 1e-3
    # make_samples adds to an existing results.csv and skips names already there
    samples = tmp_path / "samples"
    cmd = [sys.executable, os.path.join(root, "make_samples.py"), "--out", str(samples),
           "--topologies", "Gyroid", "--densities", "0.3", "--res", "12", "--cells", "1"]
    subprocess.run(cmd, check=True, capture_output=True)
    i = cmd.index("0.3")
    subprocess.run(cmd[:i] + ["0.4", "0.3"] + cmd[i + 1:], check=True, capture_output=True)
    with open(samples / "results.csv", newline="") as fh:
        names = [r["sample"] for r in csv.DictReader(fh)]
    assert names == ["Gyroid_sheet_d30", "Gyroid_sheet_d40"]


def test_directional_stiffness_and_warning():
    import fea_homogenize as fh
    import properties_model as pm
    solid = fh.homogenize(np.ones((4, 4, 4)), nu=0.3)
    for direction in ((1, 0, 0), (1, 1, 1), (1, 2, 3)):
        assert abs(fh.directional_modulus(solid["S"], direction) - 1.0) < 1e-6
    frac = np.zeros((10, 10, 10))
    frac[:4] = 1.0                                    # plates: soft across, stiff along
    plates = fh.homogenize(frac)
    assert fh.directional_modulus(plates["S"], (0, 0, 1)) > 100 * plates["E_diag"]
    store = {"materials": {"PLA": {"E_MPa": 3000, "fits": {"IWP|network": {
        "C": 0.84, "n": 1.45, "density_min": 0.15, "density_max": 0.4, "diag_over_axis": 0.2}}}}}
    _, _, _, warn = pm.density_for_target_es(store, "IWP", "network", 300.0, 3000.0)
    assert any("5.0x SOFTER" in w for w in warn)


def _box_tris(L, b, t):
    P = np.array([[0, 0, 0], [L, 0, 0], [L, b, 0], [0, b, 0],
                  [0, 0, t], [L, 0, t], [L, b, t], [0, b, t]], float)
    F = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
         [2, 3, 7], [2, 7, 6], [1, 2, 6], [1, 6, 5], [0, 4, 7], [0, 7, 3]]
    return P[np.array(F)]


def test_modal_matches_beam_theory_and_scales_exactly():
    import modal
    E, nu, rho = 210000.0, 0.3, 7.85 * modal.G_CM3_TO_T_MM3
    L, b, t = 100.0, 10.0, 10.0
    k = np.sqrt(E * (b * t ** 3 / 12) / (rho * b * t)) / (2 * np.pi * L ** 2)
    h = t / 6
    mask, _ = modal.voxelize(_box_tris(L, b, t), h)
    solid = (modal.isotropic_D(E, nu), rho)
    cant = modal.part_frequencies(mask, h, solid, fixed_faces=("xmin",), n_modes=2)
    assert abs(cant[0] / (1.87510 ** 2 * k) - 1) < 0.02
    free = modal.part_frequencies(mask, h, solid, n_modes=2)     # rigid modes dropped
    assert abs(free[0] / (4.73004 ** 2 * k) - 1) < 0.05 and abs(free[0] / free[1] - 1) < 1e-3
    soft = modal.part_frequencies(mask, h, (modal.isotropic_D(E / 4, nu), rho / 2),
                                  fixed_faces=("xmin",), n_modes=1)
    assert abs(soft[0] / cant[0] - np.sqrt(0.5)) < 1e-4


def test_part_check_catches_split_parts():
    import modal
    whole = np.ones((6, 6, 6), dtype=bool)
    assert modal.check_part(whole, 1.0) is None
    split = whole.copy()
    split[3] = False                                  # a gap cuts it into two pieces
    msg = modal.check_part(split, 1.0)
    assert msg and "2 separate pieces" in msg and "SOLID body" in msg


def test_face_clamp_matches_box_clamp():
    import modal
    tris = _box_tris(60.0, 10.0, 10.0) + np.array([5.0, -3.0, 2.0])   # not at the origin
    h = 10.0 / 4
    mask, lo = modal.voxelize(tris, h)
    solid = (modal.isotropic_D(3000.0, 0.35), 1.24e-9)
    by_box = modal.part_frequencies(mask, h, solid, fixed_faces=("xmin",), n_modes=2)
    face = (0, 5.0, (-3.0, 7.0), (2.0, 12.0))         # the x = 5 face, full extent
    by_face = modal.part_frequencies(mask, h, solid, n_modes=2, clamp_regions=[face], origin=lo)
    assert np.allclose(by_box, by_face, rtol=1e-6)
    half = (0, 5.0, (-3.0, 2.0), (2.0, 12.0))         # clamp only half of that face: softer
    by_half = modal.part_frequencies(mask, h, solid, n_modes=1, clamp_regions=[half], origin=lo)
    assert by_half[0] < by_face[0]
    try:
        modal.part_frequencies(mask, h, solid, n_modes=1, clamp_regions=[(0, 500.0, (0, 1), (0, 1))],
                               origin=lo)
        raise AssertionError("a face off the part was accepted")
    except ValueError:
        pass


def test_frequency_design_hits_its_target():
    import frequency_design as fd
    fit = {"C": 0.56238, "n": 1.2816, "density_min": 0.15, "density_max": 0.40,   # Gyroid sheet
           "G": {"C": 0.26131, "n": 1.3403}, "E_diag": {"C": 0.6582, "n": 1.314}}
    tris = _box_tris(80.0, 20.0, 20.0)
    part = fd.Part(tris, 3000.0, 0.35, 1.24, clamp_regions=[(0, 0.0, (0, 20), (0, 20))])
    f_lo, f_hi = part.lattice_frequency(fit, 0.15), part.lattice_frequency(fit, 0.40)
    target = 0.5 * (f_lo + f_hi)
    density, samples = fd.density_for_frequency(part, fit, target)
    assert 0.15 < density < 0.40 and len(samples) == 3
    assert abs(part.lattice_frequency(fit, density) / target - 1) < 0.01
    none, _ = fd.density_for_frequency(part, fit, 10 * f_hi)
    assert none is None
    store = {"materials": {"PLA": {"fits": {"Gyroid|sheet": fit}}}}
    hits, ranges = fd.compare_all(part, store, target)
    assert hits[0][0] == "Gyroid|sheet" and "Gyroid|sheet" in ranges
    import properties_model as pm
    bad = dict(fit, G={"C": 0.2, "n": 1.3}, E_diag={"C": 0.63, "n": 1.29})
    try:
        pm.cubic_stiffness(bad, 0.25, 3000.0)
        raise AssertionError("an impossible stiffness was accepted")
    except ValueError:
        pass


def test_skin_shell_volume_and_partial_extent():
    tris = _box_tris(30.0, 20.0, 20.0)
    g = tc.SURFACES["Gyroid"]
    t = tc.solve_threshold(g, "sheet", 0.25)
    args = (g, "sheet", t, 5.0, (0, 0, 0), (30, 20, 20))
    v0, f0 = tc.lattice_mesh(*args, voxels_per_cell=20, tri_vertices=tris)
    v1, f1 = tc.lattice_mesh(*args, voxels_per_cell=20, tri_vertices=tris, skin_mm=1.5)
    assert edges_are_shared_twice(f1)
    core = 27.0 * 17.0 * 17.0
    expected = (30 * 20 * 20 - core) + 0.25 * core
    assert abs(tc.mesh_volume(v1, f1) / expected - 1) < 0.05
    v2, f2 = tc.lattice_mesh(*args, voxels_per_cell=20, tri_vertices=tris, skin_mm=1.5,
                             skin_slabs=[(0, 0.0, 10.0)])
    assert edges_are_shared_twice(f2)
    assert tc.mesh_volume(v0, f0) < tc.mesh_volume(v2, f2) < tc.mesh_volume(v1, f1)


def test_blended_skin_matches_resolved_skin():
    import modal
    tris = _box_tris(60.0, 16.0, 16.0)
    solid = (modal.isotropic_D(3000.0, 0.35), 1.24e-9)
    lattice = (modal.isotropic_D(250.0, 0.3), 0.25 * 1.24e-9)
    fine, lo = modal.voxelize(tris, 1.0)
    resolved = modal.part_frequencies(fine, 1.0, solid, lattice, 2.0, ("xmin",), 1)[0]
    coarse, lo = modal.voxelize(tris, 4.0)                # skin is half a voxel thick here
    a = modal.solid_fraction(coarse, 4.0, 2.0)
    assert a.max() == 0.5
    blended = modal.solve_modes(coarse, 4.0, [solid, lattice], None, ("xmin",), 1, blend=a)[0]
    assert abs(blended / resolved - 1) < 0.05
    half = modal.solid_fraction(coarse, 4.0, 2.0, lo, slabs=[(0, 0.0, 30.0)])
    assert half[:7].max() == 0.5 and half[8:].max() == 0 and 0 < half[7].max() < 0.5


def test_tuner_hits_target_with_lightest_skin_design():
    import frequency_design as fd
    fit = {"C": 0.58354, "n": 1.1748, "density_min": 0.15, "density_max": 0.39,     # Diamond sheet
           "G": {"C": 0.39966, "n": 1.4098}, "E_diag": {"C": 0.67392, "n": 1.4096}}
    tris = _box_tris(20.0, 20.0, 60.0)
    part = fd.Part(tris, 3000.0, 0.35, 1.24, clamp_regions=[(2, 0.0, (0, 20), (0, 20))],
                   voxels_across=6)
    plain_lo = part.design(fit, 0.15)[0]
    plain_hi = part.design(fit, 0.39)[0]
    target = 1.08 * plain_hi                          # out of reach by density alone
    result = fd.tune(part, fit, target, min_skin_mm=0.8)
    best = result["best"]
    assert best and abs(best["f"] / target - 1) < 0.011 and best["skin_mm"] >= 0.8
    f_check, mass_check = part.design(fit, best["density"], best["skin_mm"], best["extent_mm"])
    assert abs(f_check / best["f"] - 1) < 1e-4 and abs(mass_check - best["mass"]) < 1e-9
    inside = fd.tune(part, fit, 0.5 * (plain_lo + plain_hi), min_skin_mm=0.8)
    by_density = [c for c in inside["candidates"] if c["skin_mm"] == 0]
    assert by_density and inside["best"]["mass"] <= by_density[0]["mass"]
    assert fd.tune(part, fit, 0.5 * plain_lo)["best"] is None
    limited = fd.tune(part, fit, target, min_skin_mm=0.8, density_min=0.25)
    assert limited["best"]["density"] >= 0.25


def test_installer_picks_the_right_files():
    import lib_installer as li
    mac = dict(py=(3, 14), system="mac", machine="arm64", os_version=(15, 0))
    win = dict(py=(3, 14), system="win", machine="amd64", os_version=(0, 0))
    assert li.wheel_ok("numpy-2.3.4-cp314-cp314-macosx_14_0_arm64.whl", **mac)
    assert not li.wheel_ok("numpy-2.3.4-cp314-cp314-macosx_14_0_x86_64.whl", **mac)
    assert not li.wheel_ok("numpy-2.3.4-cp314-cp314t-macosx_14_0_arm64.whl", **mac)   # free-threaded
    assert not li.wheel_ok("numpy-2.3.4-cp313-cp313-macosx_14_0_arm64.whl", **mac)
    assert not li.wheel_ok("numpy-2.3.4-cp314-cp314-macosx_26_0_arm64.whl", **mac)    # needs newer macOS
    assert li.wheel_ok("numpy-2.3.4-cp314-cp314-win_amd64.whl", **win)
    assert not li.wheel_ok("numpy-2.3.4-cp314-cp314-win32.whl", **win)
    assert li.wheel_ok("lazy_loader-0.4-py3-none-any.whl", **win)
    assert not li.wheel_ok("numpy-2.3.4.tar.gz", **win)
    meta = {"releases": {
        "3.0.0rc1": [{"filename": "x-3.0.0rc1-cp314-cp314-win_amd64.whl"}],
        "2.10.0": [{"filename": "x-2.10.0-cp313-cp313-win_amd64.whl"}],
        "2.9.0": [{"filename": "x-2.9.0-cp314-cp314-win_amd64.whl", "yanked": True}],
        "2.2.0": [{"filename": "x-2.2.0-cp314-cp314-win_amd64.whl"}]}}
    assert li.choose_file(meta, **win)[0] == "2.2.0"     # newest usable: not rc, not yanked


def test_static_deflection_matches_beam_theory():
    import modal
    E, nu, L, b = 210000.0, 0.3, 100.0, 10.0
    h = b / 6
    mask, lo = modal.voxelize(_box_tris(L, b, b), h)
    solid = [(modal.isotropic_D(E, nu), 7.85e-9)]
    tip = (0, L, (0, b), (0, b), (0.0, 0.0, -100.0))               # 100 N down on the end face
    out = modal.solve_static(mask, h, solid, np.zeros(mask.shape, np.int8), [tip],
                             clamp_regions=[(0, 0.0, (0, b), (0, b))], origin=lo)
    G = E / (2 * (1 + nu))
    theory = 100 * L ** 3 / (3 * E * b ** 4 / 12) + 100 * L / (5 / 6 * G * b * b)   # bending + shear
    assert abs(out["at_load_mm"] / theory - 1) < 0.03 and out["max_mm"] >= out["at_load_mm"]
    double = modal.solve_static(mask, h, [(modal.isotropic_D(E / 2, nu), 1e-9)],
                                np.zeros(mask.shape, np.int8), [tip],
                                clamp_regions=[(0, 0.0, (0, b), (0, b))], origin=lo)
    assert abs(double["at_load_mm"] / out["at_load_mm"] - 2) < 1e-5     # half as stiff, twice the sag


def test_load_case_design_meets_the_limit_at_low_mass():
    import frequency_design as fd
    fit = {"C": 0.58354, "n": 1.1748, "density_min": 0.15, "density_max": 0.39,     # Diamond sheet
           "G": {"C": 0.39966, "n": 1.4098}, "E_diag": {"C": 0.67392, "n": 1.4096}}
    tris = _box_tris(20.0, 20.0, 60.0)
    part = fd.Part(tris, 3000.0, 0.35, 1.24, clamp_regions=[(2, 0.0, (0, 20), (0, 20))],
                   voxels_across=6, loads=[(2, 60.0, (0, 20), (0, 20), (20.0, 0.0, 0.0))])
    solid, _ = part.deflection()
    soft, _ = part.deflection(fit, 0.15)
    assert solid < soft
    easy = fd.tune_deflection(part, fit, 2 * soft)["best"]            # already met: lightest, no skin
    assert easy["skin_mm"] == 0 and abs(easy["density"] - 0.15) < 1e-9
    limit = 0.4 * soft                                               # needs help from a skin
    best = fd.tune_deflection(part, fit, limit)["best"]
    assert best["deflection_mm"] <= limit and best["deflection_mm"] > 0.97 * limit
    assert best["skin_mm"] >= 0.8 and best["mass"] < 0.6
    assert fd.tune_deflection(part, fit, 0.5 * solid)["best"] is None  # stiffer than solid: impossible


def test_surface_allowance_and_auto_resolution():
    import frequency_design as fd
    assert tc.surface_stiffness_factor("Gyroid", "sheet", 4) == 0.864
    assert abs(tc.surface_stiffness_factor("Gyroid", "sheet", 8) - 0.932) < 1e-9     # half the shortfall
    assert tc.surface_stiffness_factor("IWP", "network", 4) == 1.0
    assert tc.surface_stiffness_factor("Custom", "sheet", 4) == 1.0
    fit = {"C": 0.56238, "n": 1.2816, "density_min": 0.15, "density_max": 0.40,
           "G": {"C": 0.26131, "n": 1.3403}, "E_diag": {"C": 0.6582, "n": 1.314}}
    part = fd.Part(_box_tris(20.0, 20.0, 60.0), 3000.0, 0.35, 1.24, voxels_across=6,
                   clamp_regions=[(2, 0.0, (0, 20), (0, 20))],
                   loads=[(2, 60.0, (0, 20), (0, 20), (20.0, 0.0, 0.0))])
    plain = part.deflection(fit, 0.2)[0]
    f_plain = part.design(fit, 0.2)[0]
    k = part.set_lattice("Gyroid", "sheet", 5.0)                    # about 4 cells across
    assert 18.0 < part.wall_mm <= 20.0
    assert k == tc.surface_stiffness_factor("Gyroid", "sheet", part.wall_mm / 5.0) and 0.84 < k < 0.87
    assert abs(part.deflection(fit, 0.2)[0] / plain - 1 / k) < 1e-9          # softer by the allowance
    assert abs(part.design(fit, 0.2)[0] / f_plain - np.sqrt(k)) < 1e-4
    full_skin = part.deflection(fit, 0.2, 1.0)[0]
    part.surface_k = 1.0
    assert abs(part.deflection(fit, 0.2, 1.0)[0] - full_skin) < 1e-12        # full skin: no allowance
    part.set_lattice("Gyroid", "network", 5.0)
    assert part._surface(1.0, None) == part.surface_k                        # networks keep it
    g = tc.SURFACES["Gyroid"]
    res = tc.resolution_for(g, "sheet", 0.15, 10.0)
    wall = tc.wall_thickness_mm(g, tc.solve_threshold(g, "sheet", 0.15), 10.0)
    assert res % 2 == 0 and wall / (10.0 / res) >= 1.45
    assert tc.resolution_for(g, "network", 0.15, 10.0) == 20


def test_thin_and_hollow_parts_are_modelled_at_their_wall_thickness():
    import modal
    import frequency_design as fd
    plate = _box_tris(100.0, 60.0, 6.0)
    assert abs(modal.wall_thickness(plate) - 6.0) < 0.3
    part = fd.Part(plate, 3000.0, 0.35, 1.24)
    assert part.across >= 4 and abs(part.mass_g / (100 * 60 * 6 * 1.24e-3) - 1) < 0.01
    # a square tube: the wall (4 mm), not the outer size (30 mm), sets the model
    outer, inner = _box_tris(30.0, 30.0, 40.0), _box_tris(22.0, 22.0, 40.0) + np.array([4.0, 4.0, 0.0])
    tube = np.concatenate([outer, inner[:, ::-1]])          # inner faces flipped: a hole
    assert abs(modal.wall_thickness(tube) - 4.0) < 0.8      # corners are a little thicker
    part = fd.Part(tube, 3000.0, 0.35, 1.24)
    true_mass = (30 * 30 - 22 * 22) * 40 * 1.24e-3
    assert abs(part.mass_g / true_mass - 1) < 0.05 and part.across >= 4


def test_crumbs_are_removed():
    big = _box_tris(10.0, 10.0, 10.0).reshape(-1, 3)
    crumb = (_box_tris(0.5, 0.5, 0.5) + 20.0).reshape(-1, 3)
    verts = np.concatenate([big, crumb]).astype(np.float32)
    faces = np.arange(len(verts)).reshape(-1, 3)
    # weld duplicate corners so each box is one connected piece
    uniq, inverse = np.unique(verts, axis=0, return_inverse=True)
    v, f = tc.remove_crumbs(uniq, inverse.reshape(-1)[faces])
    assert len(f) == 12 and v.max() <= 10.0


def test_any_face_can_be_clamped_or_loaded():
    import modal
    import frequency_design as fd
    from skimage.measure import marching_cubes
    tris = _box_tris(60.0, 12.0, 12.0)
    end = tris[np.all(np.isclose(tris[:, :, 0], 0.0), axis=1)]          # the x = 0 face, as triangles
    tip = tris[np.all(np.isclose(tris[:, :, 0], 60.0), axis=1)]
    rect = fd.Part(tris, 3000.0, 0.35, 1.24, clamp_regions=[(0, 0.0, (0, 12), (0, 12))],
                   loads=[(0, 60.0, (0, 12), (0, 12), (0.0, 0.0, -10.0))])
    face = fd.Part(tris, 3000.0, 0.35, 1.24, clamp_regions=[{"tris": end}],
                   loads=[{"tris": tip, "force": (0.0, 0.0, -10.0)}])
    assert abs(face.frequency() / rect.frequency() - 1) < 0.01
    assert abs(face.deflection()[0] / rect.deflection()[0] - 1) < 0.03
    assert abs(face.max_extent() - rect.max_extent()) < 1.0

    # a plate held by a bolt hole (a curved face), loaded on its far end
    s = 0.5
    ax = [np.arange(-2 * s, hi + 3 * s, s) for hi in (60.0, 24.0, 8.0)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    box = np.maximum.reduce([-X, X - 60, -Y, Y - 24, -Z, Z - 8])
    field = np.maximum(box, 4.0 - np.hypot(X - 10, Y - 12)).astype(np.float32)     # hole r = 4
    v, f, _, _ = marching_cubes(field, 0.0, spacing=(s, s, s), gradient_direction="descent")
    plate = (v - 2 * s)[f]
    centre = plate.mean(axis=1)
    hole = plate[np.hypot(centre[:, 0] - 10, centre[:, 1] - 12) < 4.6]
    far = plate[centre[:, 0] > 59.7]
    part = fd.Part(plate, 3000.0, 0.35, 1.24, clamp_regions=[{"tris": hole}],
                   loads=[{"tris": far, "force": (0.0, 0.0, -5.0)}])
    r = np.hypot(part.clamp_points[:, 0] - 10, part.clamp_points[:, 1] - 12)
    assert len(part.clamp_points) > 8 and r.max() < 4 + 1.5 * part.h and r.min() > 4 - 1.5 * part.h
    assert part.frequency() > 0 and 0 < part.deflection()[0] < 5
    # a partial skin grows outwards from the hole, in the model and in the generated mesh
    fit = {"C": 0.58354, "n": 1.1748, "density_min": 0.15, "density_max": 0.39,
           "G": {"C": 0.39966, "n": 1.4098}, "E_diag": {"C": 0.67392, "n": 1.4096}}
    none, part_skin, full = (part.deflection(fit, 0.2, 0.8, e)[1] for e in (0.0, 20.0, None))
    assert none < part_skin < full
    g = tc.SURFACES["Gyroid"]
    t = tc.solve_threshold(g, "sheet", 0.3)
    args = (g, "sheet", t, 4.0, (0, 0, 0), (60, 24, 8))
    vol = lambda **k: tc.mesh_volume(*tc.lattice_mesh(*args, voxels_per_cell=12, tri_vertices=plate, **k))
    assert vol() < vol(skin_mm=0.8, skin_near=part.skin_near(20.0)) < vol(skin_mm=0.8)
    try:
        tc.lattice_mesh(*args, voxels_per_cell=12, tri_vertices=plate, should_stop=lambda: True)
        raise AssertionError("did not stop")
    except tc.Cancelled:
        pass
