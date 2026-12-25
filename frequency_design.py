"""Phase 3: choose a lattice density for a target natural frequency (no Fusion imports).

Used by the Fusion dialog ("Set by: Frequency"). The lattice fills the part right to its
surface (no solid skin), exactly as the add-in generates it, with its cell axes along X/Y/Z.
"""
import numpy as np

import modal
import properties_model as pm
import tpms_core as tc


class Part:
    """A part's voxel model plus its material and clamps, ready for repeated solves."""

    def __init__(self, tris_mm, E_s_mpa, nu, density_g_cm3, clamp_regions=(), voxels_across=8,
                 loads=()):
        self.h, self.wall_mm, self.across = modal.model_voxel_size(tris_mm, across=voxels_across)
        # each voxel carries the fraction of it that lies inside the part
        self.fill, self.origin = modal.voxelize_fraction(tris_mm, self.h)
        self.mask = self.fill > 0.02
        problem = modal.check_part(self.mask, self.h)
        if problem:
            raise ValueError(problem)
        self.E_s, self.nu = E_s_mpa, nu
        self.rho_s = density_g_cm3 * modal.G_CM3_TO_T_MM3
        self.solid = (modal.isotropic_D(E_s_mpa, nu), self.rho_s)
        self.clamps = list(clamp_regions)
        self.loads = list(loads)                       # [(axis, pos, ext, ext, (Fx, Fy, Fz) N)]
        self.mass_g = self.fill[self.mask].sum() * self.h ** 3 * self.rho_s * 1e6
        # distance of every voxel from the clamped faces (mm): a partial skin grows from there
        self.clamp_points = modal.clamped_node_coords(self.mask, self.h, self.clamps, self.origin)
        self.clamp_distance = None
        if len(self.clamp_points):
            from scipy.spatial import cKDTree
            centres = np.stack(np.meshgrid(*[self.origin[d] + self.h * (np.arange(self.mask.shape[d]) + 0.5)
                                             for d in range(3)], indexing="ij"), axis=-1)
            self.clamp_distance = cKDTree(self.clamp_points).query(centres.reshape(-1, 3))[0] \
                .reshape(self.mask.shape)
        self._warm = {}                                # previous mode shapes, to start the next solve
        self.surface_k = 1.0                           # see set_lattice()
        self.skin_relief = True

    # --- allowance for cells cut at the surface ---------------------------------------
    def thinnest_mm(self):
        """Wall thickness the lattice has to fit across (a tube's wall, not its diameter)."""
        return self.wall_mm

    def _mass_fraction(self, share, density):
        w = self.fill[self.mask]
        return float(((share[self.mask] + (1.0 - share[self.mask]) * density) * w).sum() / w.sum())

    def set_lattice(self, topology, kind, cell_size_mm):
        """Tell the model which lattice and cell size it is predicting, so it can allow for
        the weaker cut cells at the surface. Returns the stiffness factor (1 = no allowance)."""
        cells = self.thinnest_mm() / cell_size_mm if cell_size_mm else None
        self.surface_k = tc.surface_stiffness_factor(topology, kind, cells)
        self.skin_relief = kind == "sheet"
        return self.surface_k

    def _surface(self, skin_mm, extent_mm):
        """Stiffness factor for a design. A skin supports the cut cells of SHEET lattices:
        measured on Gyroid sheet, a skin over 39% of the part removed 63% of the shortfall and
        a skin over the whole part removed all of it, which (1 - covered share)^2 reproduces.
        For NETWORK lattices a partial skin gave little or no relief (Gyroid and Diamond
        network), so they keep the full allowance."""
        if skin_mm <= 0 or (extent_mm is not None and extent_mm <= 0) or not self.skin_relief:
            return self.surface_k
        reach = self.max_extent()
        covered = 1.0 if extent_mm is None or not reach else min(extent_mm / reach, 1.0)
        return 1.0 - (1.0 - self.surface_k) * (1.0 - covered) ** 2

    def frequency(self, lattice=None):
        """First natural frequency (Hz): solid part, or lattice-filled if lattice=(D, rho)."""
        material = [self.solid if lattice is None else lattice]
        return float(modal.solve_modes(self.mask, self.h, material, np.zeros(self.mask.shape, np.int8),
                                       (), 1, weights=self.fill, clamp_regions=self.clamps,
                                       origin=self.origin, warm=self._warm)[0])

    def lattice_frequency(self, fit, density):
        return self.design(fit, density)[0]

    # --- designs with a solid skin -------------------------------------------------
    def skin_cover(self, extent_mm):
        """Per-voxel share that a skin reaching extent_mm from the clamped faces covers
        (None = skin everywhere)."""
        if extent_mm is None or self.clamp_distance is None:
            return None
        return np.clip((extent_mm - self.clamp_distance) / self.h + 0.5, 0.0, 1.0)

    def skin_near(self, extent_mm):
        """What the lattice generator needs to build that partial skin: (points on the
        clamped faces, reach mm). None = skin everywhere."""
        if extent_mm is None or self.clamp_distance is None:
            return None
        return self.clamp_points, float(extent_mm)

    def max_extent(self):
        """Farthest the part reaches from a clamped face (mm), or None for a free part."""
        if self.clamp_distance is None:
            return None
        return float(self.clamp_distance[self.mask].max())

    def design(self, fit, density, skin_mm=0.0, extent_mm=None):
        """(first frequency Hz, mass as a fraction of solid) of lattice + skin."""
        share = modal.solid_fraction(self.mask, self.h, skin_mm, self.origin,
                                     cover=self.skin_cover(extent_mm))
        lattice = (pm.cubic_stiffness(fit, density, self.E_s), density * self.rho_s)
        f = modal.solve_modes(self.mask, self.h, [self.solid, lattice], None, (), 1,
                              weights=self.fill, clamp_regions=self.clamps, origin=self.origin,
                              blend=share, warm=self._warm)[0]
        mass = self._mass_fraction(share, density)
        return float(f) * np.sqrt(self._surface(skin_mm, extent_mm)), float(mass)

    # --- load cases ------------------------------------------------------------------
    def deflection(self, fit=None, density=None, skin_mm=0.0, extent_mm=None):
        """(largest deflection mm, mass fraction) under self.loads; solid part if fit is None."""
        if fit is None:
            out = modal.solve_static(self.mask, self.h, [self.solid], np.zeros(self.mask.shape, np.int8),
                                     self.loads, weights=self.fill, clamp_regions=self.clamps,
                                     origin=self.origin)
            return out["max_mm"], 1.0
        share = modal.solid_fraction(self.mask, self.h, skin_mm, self.origin,
                                     cover=self.skin_cover(extent_mm))
        lattice = (pm.cubic_stiffness(fit, density, self.E_s), density * self.rho_s)
        out = modal.solve_static(self.mask, self.h, [self.solid, lattice], None, self.loads,
                                 weights=self.fill, clamp_regions=self.clamps, origin=self.origin,
                                 blend=share)
        mass = self._mass_fraction(share, density)
        return out["max_mm"] / self._surface(skin_mm, extent_mm), float(mass)

    def stiffness_measure(self, fit, density, skin_mm=0.0, extent_mm=None):
        """(1 / deflection, mass fraction): bigger is stiffer, so tune() can raise it to a target."""
        d, mass = self.deflection(fit, density, skin_mm, extent_mm)
        return 1.0 / d, mass


def density_for_frequency(part, fit, target_hz):
    """Density giving target_hz with this fit, or None if out of the tested range.

    Returns (density or None, [(density, f1)] at the low, middle and high end of the range).
    Frequency against density is close to a power law, so it is interpolated in log-log.
    """
    lo, hi = fit["density_min"], fit["density_max"]
    samples = [(d, part.lattice_frequency(fit, d)) for d in (lo, float(np.sqrt(lo * hi)), hi)]
    f = np.array([s[1] for s in samples])
    if not min(f) <= target_hz <= max(f):
        return None, samples
    order = np.argsort(f)
    dens = np.array([s[0] for s in samples])[order]
    return float(np.exp(np.interp(np.log(target_hz), np.log(f[order]), np.log(dens)))), samples


def compare_all(part, store, target_hz, progress=None, cell_size_mm=None):
    """Every fitted lattice that reaches target_hz, lightest first.

    Returns (hits, ranges): hits = [(key, density)], ranges = {key: (f_min, f_max)}.
    """
    fits = {}
    for m in store.get("materials", {}).values():
        for key, fit in m.get("fits", {}).items():
            if "G" in fit and "E_diag" in fit:
                fits.setdefault(key, fit)
    hits, ranges = [], {}
    for i, (key, fit) in enumerate(sorted(fits.items())):
        if progress:
            progress(i, len(fits), key)
        if cell_size_mm:
            part.set_lattice(*key.split("|"), cell_size_mm)
        density, samples = density_for_frequency(part, fit, target_hz)
        f = [s[1] for s in samples]
        ranges[key] = (min(f), max(f))
        if density is not None:
            hits.append((key, density))
    hits.sort(key=lambda kd: kd[1])                    # no skin: mass fraction = density
    return hits, ranges


def tune_deflection(part, fit, max_deflection_mm, min_skin_mm=0.8, density_min=None):
    """Lightest lattice + skin design of one topology whose deflection under part.loads stays
    at or below max_deflection_mm. Same result dict as tune(), with "deflection_mm" added
    to each design and "reach" given as (smallest, largest) deflection seen."""
    result = tune(part, fit, 1.0 / max_deflection_mm, min_skin_mm=min_skin_mm,
                  density_min=density_min, measure=part.stiffness_measure, at_least=True)
    for c in result["candidates"]:
        c["deflection_mm"] = 1.0 / c["f"]
    lo, hi = result["reach"]
    result["reach"] = (1.0 / hi, 1.0 / lo)
    return result


def tune(part, fit, target_hz, min_skin_mm=0.8, max_skin_mm=None, tol=0.004, progress=None,
         density_min=None, measure=None, at_least=False):
    """Lightest lattice + skin design of ONE topology that hits target_hz.

    Parameters tuned together: relative density, skin thickness (0, or at least
    min_skin_mm so it prints) and, when the part is clamped, how far the skin reaches
    from the clamped faces. Returns a dict:
      best        {"density", "skin_mm", "extent_mm" (None = whole part), "f", "mass"} or None
      candidates  every design found that hits the target, lightest first
      reach       (lowest, highest) frequency seen, to explain an unreachable target
    density_min raises the lowest density allowed (the dialog uses it to keep sheet walls
    at or above the printer's minimum wall).

    For each density the search walks one path of growing skin: first the thinnest skin
    reaching further and further from the clamp (until that stops raising the frequency),
    then that skin getting thicker. The first crossing of the target is the lightest design
    on the path; it is then refined until it is within tol of the target.
    """
    lo, hi = fit["density_min"], fit["density_max"]
    if density_min:                                    # e.g. walls must be thick enough to print
        lo = max(lo, density_min)
        if lo >= hi:
            raise ValueError("the lowest allowed density is above this lattice's tested range")
    densities = [lo, float(np.sqrt(lo * hi)), hi]
    # measure(fit, density, skin, extent) -> (value, mass). Default: first natural frequency.
    # at_least=True: the value only has to REACH the target (a limit, not an exact hit), so a
    # design already above it is accepted as it is; the search aims just above the target.
    measure = measure or part.design
    if at_least:
        target_hz = target_hz * (1.0 + tol)
    span = np.array(part.mask.shape) * part.h
    t_max = max_skin_mm or max(min_skin_mm, 0.25 * span.min())
    reach_mm = part.max_extent()
    cache, seen, count = {}, [], [0]

    def evaluate(d, skin, extent):
        key = (round(d, 6), round(skin, 5), None if extent is None else round(extent, 4))
        if key not in cache:
            f, mass = measure(fit, d, skin, extent)
            cache[key] = {"density": d, "skin_mm": skin if (extent is None or extent > 0) else 0.0,
                          "extent_mm": extent, "f": f, "mass": mass}
            seen.append(f)
            count[0] += 1
            if progress:
                progress(count[0])
        return cache[key]

    def thicker(start):
        steps, t = [], start
        while t < t_max:
            t = min(t * 1.6, t_max)
            steps.append(t)
        return steps

    def refine(d, a, b):
        """Design between path points a and b (skin, extent) that hits the target."""
        fa, fb = evaluate(d, *a)["f"], evaluate(d, *b)["f"]
        u_lo, u_hi, best = 0.0, 1.0, evaluate(d, *b)
        for _ in range(8):                             # regula falsi with a bisection safeguard
            if abs(best["f"] / target_hz - 1) <= tol:
                break
            u = u_lo + (target_hz - fa) * (u_hi - u_lo) / (fb - fa)
            if not u_lo + 0.05 * (u_hi - u_lo) < u < u_hi - 0.05 * (u_hi - u_lo):
                u = 0.5 * (u_lo + u_hi)
            skin = a[0] + u * (b[0] - a[0])
            extent = None if b[1] is None else a[1] + u * (b[1] - a[1])
            best = evaluate(d, skin, extent)
            if best["f"] < target_hz:
                u_lo, fa = u, best["f"]
            else:
                u_hi, fb = u, best["f"]
        return best if abs(best["f"] / target_hz - 1) <= 2.5 * tol else None

    candidates = []
    for d in densities:
        start = (min_skin_mm, 0.0) if reach_mm else None      # zero reach = no skin
        base = evaluate(d, *(start or (0.0, None)))
        if abs(base["f"] / target_hz - 1) <= tol or (at_least and base["f"] >= target_hz):
            candidates.append(base)
            continue
        if base["f"] > target_hz:
            continue                                   # too stiff at this density even with no skin
        # Leg 1: thinnest skin, reaching further from the clamp while that still helps.
        path = [start] if reach_mm else []
        if reach_mm:
            for frac in (0.25, 0.5, 0.75, 1.0):
                point = (min_skin_mm, frac * reach_mm)
                if evaluate(d, *point)["f"] < evaluate(d, *path[-1])["f"]:
                    break
                path.append(point)
                if evaluate(d, *point)["f"] >= target_hz:
                    break
        else:
            path.append((min_skin_mm, None))           # free part: skin everywhere
        # Leg 2: the same skin, thicker.
        if evaluate(d, *path[-1])["f"] < target_hz:
            for t in thicker(min_skin_mm):
                path.append((t, path[-1][1]))
                if evaluate(d, *path[-1])["f"] >= target_hz:
                    break
        for a, b in zip(path, path[1:]):
            if evaluate(d, *a)["f"] < target_hz <= evaluate(d, *b)["f"]:
                found = refine(d, a, b)
                if found:
                    candidates.append(found)
                break
        else:
            if not reach_mm and base["f"] < target_hz <= evaluate(d, *path[0])["f"]:
                pass                                   # free part: gap below the thinnest printable skin

    # density alone (no skin), when the target lies inside that range
    f0 = [evaluate(d, *((min_skin_mm, 0.0) if reach_mm else (0.0, None)))["f"] for d in densities]
    if min(f0) < target_hz < max(f0):
        order = np.argsort(f0)
        d_star = float(np.exp(np.interp(np.log(target_hz), np.log(np.array(f0)[order]),
                                        np.log(np.array(densities)[order]))))
        only = evaluate(d_star, 0.0, None)
        if abs(only["f"] / target_hz - 1) <= 2.5 * tol:
            candidates.append(only)

    for c in candidates:                               # tidy: a skin with zero reach is no skin
        if c["extent_mm"] is not None and (c["extent_mm"] <= 0 or c["skin_mm"] <= 0):
            c["skin_mm"], c["extent_mm"] = 0.0, None
        elif c["extent_mm"] is not None and reach_mm and c["extent_mm"] >= reach_mm - 1e-6:
            c["extent_mm"] = None                      # reaches the whole part
    # A skin patch only a few mm long is not worth building: prefer the next design if any.
    sensible = [c for c in candidates
                if c["extent_mm"] is None or c["extent_mm"] >= max(5.0, 3 * c["skin_mm"])]
    candidates = sensible or candidates
    candidates.sort(key=lambda c: c["mass"])
    return {"best": candidates[0] if candidates else None, "candidates": candidates,
            "reach": (min(seen), max(seen)), "solves": count[0]}
