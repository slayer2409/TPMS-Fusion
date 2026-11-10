"""TPMS Designer: Fusion add-in, Phase 1.

Adds a "TPMS Lattice" button to Solid > Create. The user picks a body, a topology,
sheet or network, a cell size and a TARGET RELATIVE DENSITY; the add-in solves for
the level-set threshold, builds the lattice clipped to the body, and imports it as
a mesh body. All maths lives in tpms_core.py (no Fusion imports, testable on its own).
"""
import os
import sys
import tempfile
import traceback

import adsk.core
import adsk.fusion

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB = os.path.join(_HERE, "lib")
sys.path.insert(0, _LIB)                               # bundled numpy + scikit-image
sys.path.insert(0, _HERE)

# Fusion's Python keeps modules in memory between add-in restarts, so after an update the
# off/on toggle would still use the OLD tpms_core etc. Forget them so they load fresh.
for _module in ("tpms_core", "properties_model", "stl_writer", "fea_homogenize"):
    sys.modules.pop(_module, None)

# A failed import here would stop the add-in silently, so catch it and report it in run().
_IMPORT_ERROR = None
try:
    import numpy as np                                 # noqa: E402
    import tpms_core as tc                             # noqa: E402
    import properties_model as pm                      # noqa: E402
    from stl_writer import write_binary_stl            # noqa: E402
except Exception:
    _IMPORT_ERROR = traceback.format_exc()


def _diagnosis():
    lib_ok = os.path.isdir(os.path.join(_LIB, "numpy"))
    skimage_ok = os.path.isdir(os.path.join(_LIB, "skimage"))
    built_for = sorted({f.split(".")[-2] for root, _, files in os.walk(os.path.join(_LIB, "numpy", "_core"))
                        for f in files if f.endswith(".so") and "cpython" in f})[:1] if lib_ok else []
    import platform
    return (f"Fusion's Python: {sys.version_info.major}.{sys.version_info.minor} on {platform.machine()}\n"
            f"lib folder: {_LIB}\n"
            f"numpy in lib: {'yes' if lib_ok else 'NO'}   scikit-image in lib: {'yes' if skimage_ok else 'NO'}\n"
            f"numpy in lib built for: {built_for[0] if built_for else 'unknown'}")

CMD_ID = "tpmsDesignerLattice"
PANEL_ID = "SolidCreatePanel"
CM = 10.0                                              # Fusion API length unit is cm

_app = None
_ui = None
_handlers = []                                         # keep handlers alive
_store = {"materials": {}}                             # fitted properties, reloaded per dialog
_materials = {}                                        # your own materials.json entries
SET_DENSITY = "Relative density"
SET_STIFFNESS = "Stiffness E* (MPa)"
FROM_BODY = "From selected body (Fusion material)"


def _fail(where):
    if _ui:
        _ui.messageBox(f"TPMS Designer failed in {where}:\n\n{traceback.format_exc()}")


# ---------------------------------------------------------------------------
# Reading the dialog
# ---------------------------------------------------------------------------
class InputProblem(ValueError):
    """A settings problem to show the user plainly (not a bug)."""


def _read_inputs(inputs):
    topo = inputs.itemById("topology").selectedItem.name
    surface = tc.get_surface(inputs.itemById("equation").value) if topo == "Custom" \
        else tc.SURFACES[topo]
    kind = inputs.itemById("kind").selectedItem.name.split()[0].lower()   # sheet/network
    p = {
        "surface": surface, "topology": topo, "kind": kind,
        "cell_mm": inputs.itemById("cell").value * CM,
        "density": inputs.itemById("density").value,
        "res": inputs.itemById("res").value,
        "min_wall": inputs.itemById("minwall").value * CM,
        "target_note": "", "warnings": [],
    }
    if inputs.itemById("setby").selectedItem.name == SET_STIFFNESS:
        choice = inputs.itemById("material").selectedItem.name
        target = inputs.itemById("target_E").value
        warnings = []
        if choice == FROM_BODY:
            sel = inputs.itemById("body")
            if not sel.selectionCount:
                raise InputProblem("Select a body to use its Fusion material")
            label, E_s, mat_warnings = _body_material(
                adsk.fusion.BRepBody.cast(sel.selection(0).entity))
            warnings += mat_warnings
        else:
            label, E_s = choice, float(_materials[choice]["E_MPa"])
        if not pm.materials_with_fits(_store):
            raise InputProblem("No fits yet: run run_fea.py and fit_properties.py, "
                               "then reopen this dialog")
        density, fit, source, fit_warnings = pm.density_for_target_es(
            _store, topo, kind, target, E_s, prefer=label)
        if density is None:
            raise InputProblem(fit_warnings[0])
        p.update(density=density, warnings=warnings + fit_warnings,
                 target_note=(f"{label}: Es = {pm.format_modulus(E_s)}<br>"
                              f"E* {target:.0f} MPa → density {density:.3f} "
                              f"(fit C = {fit['C']:.3f}, n = {fit['n']:.2f}, from {source} FEA)"))
    error, warning = tc.connectivity_check(topo, kind, p["density"])
    if error:
        raise InputProblem(error)
    if warning:
        p["warnings"].append(warning)
    return p


def _body_material(body):
    """(name, Young's modulus in MPa, warnings) from the body's Fusion physical material."""
    mat = body.material
    props = mat.materialProperties

    def prop(prop_id, name):
        return props.itemById(prop_id) or props.itemByName(name)

    young = prop("structural_Young_modulus", "Young's Modulus")
    if young is None:
        raise InputProblem(f"'{mat.name}' has no Young's modulus. Pick another material, "
                           "or choose one of yours in the Material list")
    try:
        E_s = pm.to_mpa(young.value, young.units)
    except pm.UnknownUnits as exc:
        raise InputProblem(f"{exc}. Choose one of your own materials instead")
    warnings = []
    xyz = [prop(f"structural_Young_modulus_{a}", f"Young's Modulus {a}") for a in "XYZ"]
    values = [pm.to_mpa(q.value, q.units) for q in xyz if q is not None]
    if len(values) == 3 and max(values) > 1.01 * min(values):
        warnings.append(f"'{mat.name}' is anisotropic (E from {pm.format_modulus(min(values))} "
                        f"to {pm.format_modulus(max(values))}); using its main value")
    return mat.name, E_s, warnings


def _body_triangles_mm(body):
    calc = body.meshManager.createMeshCalculator()
    calc.setQuality(adsk.fusion.TriangleMeshQualityOptions.NormalQualityTriangleMesh)
    mesh = calc.calculate()
    pts = np.array(mesh.nodeCoordinatesAsDouble, dtype=float).reshape(-1, 3) * CM
    idx = np.array(mesh.nodeIndices, dtype=int).reshape(-1, 3)
    return pts[idx]


# ---------------------------------------------------------------------------
# Event handlers
# ---------------------------------------------------------------------------
class CommandCreatedHandler(adsk.core.CommandCreatedEventHandler):
    def notify(self, args):
        try:
            cmd = args.command
            inputs = cmd.commandInputs

            sel = inputs.addSelectionInput("body", "Body", "Select the solid body to fill")
            sel.addSelectionFilter("SolidBodies")
            sel.setSelectionLimits(1, 1)

            topo = inputs.addDropDownCommandInput(
                "topology", "Topology", adsk.core.DropDownStyles.TextListDropDownStyle)
            for i, name in enumerate(list(tc.SURFACES) + ["Custom"]):
                topo.listItems.add(name, i == 0)
            eq = inputs.addStringValueInput(
                "equation", "Equation f(x,y,z)", "sin(x)*cos(y) + sin(y)*cos(z) + sin(z)*cos(x)")
            eq.isVisible = False

            kind = inputs.addDropDownCommandInput(
                "kind", "Type", adsk.core.DropDownStyles.TextListDropDownStyle)
            kind.listItems.add("Sheet (thin walls)", True)
            kind.listItems.add("Network (solid)", False)

            inputs.addValueInput("cell", "Cell size", "mm", adsk.core.ValueInput.createByString("6 mm"))

            global _store, _materials
            _store = pm.load()                         # pick up new fits without restarting
            _materials = pm.load_materials()
            setby = inputs.addDropDownCommandInput(
                "setby", "Set by", adsk.core.DropDownStyles.TextListDropDownStyle)
            setby.listItems.add(SET_DENSITY, True)
            setby.listItems.add(SET_STIFFNESS, False)
            inputs.addFloatSpinnerCommandInput("density", "Target relative density", "", 0.05, 0.80, 0.01, 0.25)
            mat = inputs.addDropDownCommandInput(
                "material", "Material", adsk.core.DropDownStyles.TextListDropDownStyle)
            for i, name in enumerate([FROM_BODY] + list(_materials)):
                mat.listItems.add(name, i == 0)
            target = inputs.addFloatSpinnerCommandInput(
                "target_E", "Target stiffness E* (MPa)", "", 1.0, 500000.0, 10.0, 300.0)
            mat.isVisible = target.isVisible = False
            inputs.addIntegerSpinnerCommandInput("res", "Voxels per cell", 8, 48, 2, 20)
            inputs.addValueInput("minwall", "Printer min wall", "mm", adsk.core.ValueInput.createByString("0.4 mm"))
            inputs.addTextBoxCommandInput("info", "Estimate", "", 3, True)

            for handler, event in ((ExecuteHandler(), cmd.execute),
                                   (InputChangedHandler(), cmd.inputChanged)):
                event.add(handler)
                _handlers.append(handler)
            _update_info(inputs)
        except Exception:
            _fail("dialog creation")


def _update_info(inputs):
    """Live estimate: threshold, wall thickness, and a warning if walls are too thin."""
    try:
        p = _read_inputs(inputs)
        t = tc.solve_threshold(p["surface"], p["kind"], p["density"], n=48)
        msg = (p["target_note"] + "<br>") if p["target_note"] else ""
        msg += "".join(f"<b>Warning: {w}</b><br>" for w in p["warnings"])
        msg += f"Threshold t = {t:.3f}"
        if p["kind"] == "sheet":
            wall = tc.wall_thickness_mm(p["surface"], t, p["cell_mm"], n=48)
            voxel = p["cell_mm"] / p["res"]
            msg += f"<br>Wall thickness ≈ {wall:.2f} mm (voxel {voxel:.2f} mm)"
            if wall < p["min_wall"]:
                msg += "<br><b>Warning: thinner than your printer's minimum wall</b>"
            if voxel > wall / 1.5:
                msg += "<br><b>Warning: voxels too coarse for these walls; expect holes. Raise Voxels per cell</b>"
        sel = inputs.itemById("body")
        if sel.selectionCount:
            bmin, bmax = _bbox_mm(adsk.fusion.BRepBody.cast(sel.selection(0).entity))
            _, counts = tc.grid_shape(bmin, bmax, p["cell_mm"], p["res"])
            n = int(np.prod(counts))
            msg += f"<br>Grid {counts[0]} x {counts[1]} x {counts[2]} = {n / 1e6:.1f} M points"
            tris = tc.estimate_triangles(bmin, bmax, p["cell_mm"], p["res"], p["kind"])
            msg += f"<br>Mesh ≈ {tris / 1e6:.1f} M triangles"
            if n > tc.MAX_VOXELS:
                fit = tc.max_voxels_per_cell(bmin, bmax, p["cell_mm"])
                msg += ("<br><b>Too large: set Voxels per cell to "
                        f"{fit} or less</b>" if fit else "<br><b>Too large: use a bigger cell size</b>")
            elif tris > 3e6:
                msg += "<br><b>Heavy mesh: Fusion will be slow. A bigger cell size helps most</b>"
        inputs.itemById("info").formattedText = msg
    except Exception as exc:                            # e.g. a half-typed equation
        inputs.itemById("info").formattedText = f"Check inputs: {exc}"


def _bbox_mm(body):
    box = body.boundingBox
    bmin = np.array([box.minPoint.x, box.minPoint.y, box.minPoint.z]) * CM
    bmax = np.array([box.maxPoint.x, box.maxPoint.y, box.maxPoint.z]) * CM
    return bmin, bmax


class InputChangedHandler(adsk.core.InputChangedEventHandler):
    def notify(self, args):
        try:
            inputs = args.inputs
            if args.input.id == "topology":
                inputs.itemById("equation").isVisible = args.input.selectedItem.name == "Custom"
            if args.input.id == "setby":
                by_stiffness = args.input.selectedItem.name == SET_STIFFNESS
                inputs.itemById("density").isVisible = not by_stiffness
                inputs.itemById("material").isVisible = by_stiffness
                inputs.itemById("target_E").isVisible = by_stiffness
            _update_info(inputs)
        except Exception:
            _fail("input change")


class ExecuteHandler(adsk.core.CommandEventHandler):
    def notify(self, args):
        try:
            inputs = args.command.commandInputs
            p = _read_inputs(inputs)
            body = adsk.fusion.BRepBody.cast(inputs.itemById("body").selection(0).entity)
            bmin, bmax = _bbox_mm(body)

            _ui.progressBar.showBusy("Generating TPMS lattice...")
            t = tc.solve_threshold(p["surface"], p["kind"], p["density"])
            verts, faces = tc.lattice_mesh(
                p["surface"], p["kind"], t, p["cell_mm"], bmin, bmax,
                voxels_per_cell=p["res"], tri_vertices=_body_triangles_mm(body))
            path = os.path.join(tempfile.gettempdir(), "tpms_lattice.stl")
            write_binary_stl(path, verts, faces)
            _ui.progressBar.hide()

            _import_mesh(body.parentComponent, path)
            body.isLightBulbOn = False                    # hide the original so the lattice shows
        except tc.GridTooLarge as exc:                    # a settings problem, not a bug
            _ui.progressBar.hide()
            _ui.messageBox(str(exc), "TPMS Designer: part too large for these settings")
        except InputProblem as exc:
            _ui.progressBar.hide()
            _ui.messageBox(str(exc), "TPMS Designer: check the settings")
        except Exception:
            _ui.progressBar.hide()
            _fail("lattice generation")


def _import_mesh(comp, path):
    design = adsk.fusion.Design.cast(_app.activeProduct)
    units = adsk.fusion.MeshUnits.MillimeterMeshUnit
    if design.designType == adsk.fusion.DesignTypes.ParametricDesignType:
        base = comp.features.baseFeatures.add()        # parametric designs need a base feature
        base.startEdit()
        comp.meshBodies.add(path, units, base)
        base.finishEdit()
    else:
        comp.meshBodies.add(path, units)


# ---------------------------------------------------------------------------
# Add-in entry points
# ---------------------------------------------------------------------------
def run(context):
    global _app, _ui
    try:
        _app = adsk.core.Application.get()
        _ui = _app.userInterface
        if _IMPORT_ERROR:
            report = f"{_diagnosis()}\n\n{_IMPORT_ERROR}"
            try:
                with open(os.path.join(_HERE, "tpms_error.log"), "w") as fh:
                    fh.write(report)
            except OSError:
                pass
            _ui.messageBox("TPMS Designer could not load NumPy / scikit-image.\n\n"
                           f"{report}\n\nThis report is also saved as tpms_error.log in the add-in folder.")
            return
        defs = _ui.commandDefinitions
        cmd_def = defs.itemById(CMD_ID) or defs.addButtonDefinition(
            CMD_ID, "TPMS Lattice", "Fill a body with a TPMS lattice at a target density")
        handler = CommandCreatedHandler()
        cmd_def.commandCreated.add(handler)
        _handlers.append(handler)
        panel = _ui.allToolbarPanels.itemById(PANEL_ID)
        if not panel.controls.itemById(CMD_ID):
            panel.controls.addCommand(cmd_def)
    except Exception:
        _fail("startup")


def stop(context):
    try:
        if not _ui or _IMPORT_ERROR:
            return
        panel = _ui.allToolbarPanels.itemById(PANEL_ID)
        ctrl = panel.controls.itemById(CMD_ID) if panel else None
        if ctrl:
            ctrl.deleteMe()
        cmd_def = _ui.commandDefinitions.itemById(CMD_ID)
        if cmd_def:
            cmd_def.deleteMe()
        _handlers.clear()
    except Exception:
        _fail("shutdown")
