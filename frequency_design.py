"""Phase 3: choose a lattice density for a target natural frequency (no Fusion imports).

Used by the Fusion dialog ("Set by: Frequency"). The lattice fills the part right to its
surface (no solid skin), exactly as the add-in generates it, with its cell axes along X/Y/Z.
"""
import numpy as np

import modal
import properties_model as pm


class Part:
    """A part's voxel model plus its material and clamps, ready for repeated solves."""

    def __init__(self, tris_mm, E_s_mpa, nu, density_g_cm3, clamp_regions=(), voxels_across=6):
        self.h = modal.voxel_size_for(tris_mm, min_across=voxels_across)
        self.mask, self.origin = modal.voxelize(tris_mm, self.h)
        problem = modal.check_part(self.mask, self.h)
        if problem:
            raise ValueError(problem)
        self.E_s, self.nu = E_s_mpa, nu
        self.rho_s = density_g_cm3 * modal.G_CM3_TO_T_MM3
        self.solid = (modal.isotropic_D(E_s_mpa, nu), self.rho_s)
        self.clamps = list(clamp_regions)
        self.mass_g = self.mask.sum() * self.h ** 3 * self.rho_s * 1e6

    def frequency(self, lattice=None):
        """First natural frequency (Hz): solid part, or lattice-filled if lattice=(D, rho)."""
        return float(modal.part_frequencies(self.mask, self.h, self.solid, lattice, 0.0, (), 1,
                                            clamp_regions=self.clamps, origin=self.origin)[0])

    def lattice_frequency(self, fit, density):
        return self.frequency((pm.cubic_stiffness(fit, density, self.E_s), density * self.rho_s))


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


def compare_all(part, store, target_hz, progress=None):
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
        density, samples = density_for_frequency(part, fit, target_hz)
        f = [s[1] for s in samples]
        ranges[key] = (min(f), max(f))
        if density is not None:
            hits.append((key, density))
    hits.sort(key=lambda kd: kd[1])                    # no skin: mass fraction = density
    return hits, ranges
