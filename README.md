# TPMS Designer for Autodesk Fusion

Fill a body with a TPMS lattice (Gyroid, Diamond, Primitive, IWP, Neovius, or your own
equation) designed for what the part must do: a target **density**, **stiffness** or
**natural frequency**.

## Install

1. Copy the `TPMSDesigner` folder somewhere permanent (for example Documents).
2. In Fusion: Utilities > Add-Ins > Scripts and Add-Ins > Add-Ins tab > **+** > choose the folder.
3. Select **TPMSDesigner** and click **Run**.
4. On the first run it asks to download its maths libraries (about 65 MB, once). Click **Yes**.
5. Find **TPMS Lattice** under Solid > Create.

After a Fusion update that changes its Python version, the add-in asks to download the
matching libraries again. Nothing else needs doing.

## Use

| Set by | You give | The add-in works out |
| --- | --- | --- |
| Relative density | density (and optional solid skin) | wall thickness |
| Stiffness E* (MPa) | target modulus and material | density |
| Natural frequency (Hz) | clamped faces, target frequency, material | density and solid skin, lightest design |
| Load case (max deflection) | clamped faces, loaded faces, force, deflection limit | density and solid skin, lightest design |

Fixed and loaded faces can be any shape: flat faces at any angle, bolt holes, curved
surfaces. Forces act along X, Y or Z.

**Output** can be a mesh body in Fusion, or an STL file written directly. Lattices with
thin walls reach millions of triangles; writing the STL directly skips Fusion's slow import.
The build runs in the background with a progress window and a Cancel button, the mesh
resolution is chosen automatically from the wall thickness, and loose fragments are removed.

The Result box shows what will be built and warns about walls too thin to print, lattices
that fall apart at low density, direction-dependent stiffness, and too few cells across.

Materials come from the body's Fusion physical material, or from `materials.json`
(add your own measured values there).

## What the numbers are based on

Stiffness data comes from periodic finite-element analysis of each lattice's unit cell
(`default_properties.json`). Frequencies come from a voxel finite-element model of the part.
Predictions were checked against full-geometry simulations (within about 1-4% for tuned
designs). Load-case design checks stiffness (deflection) only, not strength. The predictions
have not yet been calibrated against printed parts: treat them as
engineering estimates and test before relying on them.

## For developers

`setup_mac.sh` creates a test environment; `python -m pytest tests` runs the tests.
`make_samples.py`, `run_fea.py` and `fit_properties.py` regenerate the calibration;
`target_frequency.py` and `gate3.py` are command-line versions of the frequency tools.

Bundled at first run from PyPI under their own licences: NumPy, SciPy, scikit-image
(BSD), lazy-loader (BSD), pyamg (MIT).
