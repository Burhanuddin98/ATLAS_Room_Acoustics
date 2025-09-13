from __future__ import annotations






import atlas.ui.acoustics_gui_boot as _acgui
import atlas.ui.acoustics_boot as _acboot
import numpy as _np
import atlas.ui.acoustics_boot as _acboot
from PySide6 import QtCore, QtWidgets, QtGui
from atlas.acoustics.rt_core import shoot_ir, bands
import numpy as _np
from PySide6 import QtCore, QtWidgets, QtGui
import os
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from atlas.ui.viewport import VispyViewport
from atlas.acoustics.rt_core import shoot_ir, bands
from atlas.ui.materials_panel import MaterialsPanel
from atlas.core.scene import SceneModel
from atlas.acoustics.rt_core import shoot_ir, bands
from atlas.core.materials import MaterialAssignment, color_for_material
from atlas.io.materials import load_first_library
from atlas.acoustics.rt_core import shoot_ir, bands
from atlas.io.geometry import (
load_scene, scaled_copy, geometry_stats,
    build_environment_box, unit_environment_box,
    env_extents_from_mesh, env_surface_volume, env_floor_ceiling_walls
)
from atlas.analysis.classifier import classify_parts, default_class_to_material
from atlas.acoustics.rt_core import shoot_ir, bands
_UNIT_SCALE = {'m': 1.0, 'cm': 0.01, 'mm': 0.001}

def _fmt_area(a): return f'{a:.2f} m²'
def _fmt_vol(v):  return f'{v:.2f} m³'
def _fmt_ext(e):
    Lx, Ly, Lz = e
    return f'{Lx:.2f}×{Ly:.2f}×{Lz:.2f} m (X×Y×Z)'

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('ATLAS — Room Acoustics Simulator')
        self.resize(1600, 960)

        # State
        self.scene_model = SceneModel()
        self._assign = MaterialAssignment()
        self._classByUid = {}  # uid -> (label, confidence)
        self._classToMat = default_class_to_material()

        fallback = os.path.join(os.path.dirname(__file__), '..', 'data', 'materials.json')
        self._matlib = load_first_library(search_dir=r'C:\ATLAS\materials', fallback_pkg_path=fallback)

        # Central tabs
        self.tabs = QtWidgets.QTabWidget()
        self.viewport = VispyViewport(self)
        self.tabs.addTab(self.viewport, '3D View')
        self.tabs.addTab(QtWidgets.QWidget(), 'RT Curve')
        self.tabs.addTab(QtWidgets.QWidget(), 'Spectrogram')
        self.setCentralWidget(self.tabs)

        # Docks
        self._build_controls_dock()
        self._build_project_dock()
        self._build_materials_dock()

        # Status + Menus
        self._build_statusbar()
        self._build_menus()

        # Demo
        self.viewport.show_demo_box((3.0,3.0,3.0))
        self.infoLabel.setText('Ready — demo cube shown.')

        # FPS tick
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(lambda: self.fpsLabel.setText('FPS: ~60'))
        self._timer.start(1000)

    # -------- UI builders --------
    def _build_controls_dock(self):
        dock = QtWidgets.QDockWidget('Controls', self)
        dock.setObjectName('ControlsDock')
        dock.setFeatures(QtWidgets.QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, dock)

        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w); v.setContentsMargins(8,8,8,8); v.setSpacing(10)

        g1 = QtWidgets.QGroupBox('1. Geometry  Scene'); f1 = QtWidgets.QFormLayout(g1)
        self.units = QtWidgets.QComboBox(); self.units.addItems(['m','cm','mm'])
        self.btnApplyUnits = QtWidgets.QPushButton('Apply Units to Display')
        self.btnLoad = QtWidgets.QPushButton('Load 3D model...')
        self.btnDemo = QtWidgets.QPushButton('Show demo box')
        self.chkContain = QtWidgets.QCheckBox('Contain in environment box'); self.chkContain.setChecked(True)
        self.cmbMode = QtWidgets.QComboBox(); self.cmbMode.addItems(['OBB (oriented)','AABB (axis-aligned)'])
        self.marginSpin = QtWidgets.QDoubleSpinBox(); self.marginSpin.setRange(0.0, 1.0); self.marginSpin.setSingleStep(0.01); self.marginSpin.setValue(0.05); self.marginSpin.setSuffix(' (fraction)')
        self.btnRebuildEnv = QtWidgets.QPushButton('Rebuild Environment Box')
        self.chkWire = QtWidgets.QCheckBox('Wireframe'); self.chkWire.setChecked(True)
        self.chkSolid = QtWidgets.QCheckBox('Solid (translucent)')

        # Camera row
        self.btnFit = QtWidgets.QPushButton('Fit')
        self.btnTop = QtWidgets.QPushButton('Top')
        self.btnFront = QtWidgets.QPushButton('Front')
        self.btnRight = QtWidgets.QPushButton('Right')
        self.btnIso = QtWidgets.QPushButton('ISO')

        # Classifier row
        self.btnClassify = QtWidgets.QPushButton('Auto-Classify Parts')
        self.btnApplyByClass = QtWidgets.QPushButton('Apply Materials by Class')

        f1.addRow('Units', self.units)
        f1.addRow(self.btnApplyUnits)
        f1.addRow(self.btnLoad)
        f1.addRow(self.btnDemo)
        f1.addRow(self.chkContain)
        f1.addRow('Mode', self.cmbMode)
        f1.addRow('Margin', self.marginSpin)
        f1.addRow(self.btnRebuildEnv)
        f1.addRow(self.chkWire)
        f1.addRow(self.chkSolid)

        camRow = QtWidgets.QHBoxLayout()
        for b in (self.btnFit, self.btnTop, self.btnFront, self.btnRight, self.btnIso):
            camRow.addWidget(b)
        f1.addRow(camRow)

        f1.addRow(self.btnClassify)
        f1.addRow(self.btnApplyByClass)

        v.addWidget(g1)
        v.addStretch(1)
        dock.setWidget(w)

        # wiring (controls)
        self.btnLoad.clicked.connect(self._import_geometry)
        self.btnDemo.clicked.connect(self._show_demo)
        self.btnRebuildEnv.clicked.connect(self._rebuild_env)
        self.btnApplyUnits.clicked.connect(self._apply_units_to_display)
        self.chkWire.toggled.connect(self._toggle_wire)
        self.chkSolid.toggled.connect(self._toggle_solid)
        self.btnFit.clicked.connect(self.viewport.fit_view)
        self.btnTop.clicked.connect(lambda: self.viewport.snap_camera('top'))
        self.btnFront.clicked.connect(lambda: self.viewport.snap_camera('front'))
        self.btnRight.clicked.connect(lambda: self.viewport.snap_camera('right'))
        self.btnIso.clicked.connect(lambda: self.viewport.snap_camera('iso'))
        self.btnClassify.clicked.connect(self._auto_classify)
        self.btnApplyByClass.clicked.connect(self._apply_materials_by_class)

    def _build_project_dock(self):
        self.projectDock = QtWidgets.QDockWidget('Project', self)
        self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, self.projectDock)
        self.projectTree = QtWidgets.QTreeWidget()
        # Add "Class" column right before "Material"
        self.projectTree.setHeaderLabels(['Name','Type','Class','Material','Faces','Verts','UID'])
        self.projectTree.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.projectTree.itemSelectionChanged.connect(self._on_project_selection_changed)
        self.projectDock.setWidget(self.projectTree)

    def _build_materials_dock(self):
        self.materialsDock = QtWidgets.QDockWidget('Materials', self)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, self.materialsDock)
        self.materialsPanel = MaterialsPanel(self._matlib, self.materialsDock)
        self.materialsPanel.assignRequested.connect(self._assign_material_to_selection)
        self.materialsDock.setWidget(self.materialsPanel)

    def _build_statusbar(self):
        self.status = QtWidgets.QStatusBar(); self.setStatusBar(self.status)
        self.infoLabel = QtWidgets.QLabel(''); self.infoLabel.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.fpsLabel = QtWidgets.QLabel('FPS: --')
        self.status.addWidget(self.infoLabel, 1); self.status.addPermanentWidget(self.fpsLabel)

    def _build_menus(self):
        mb = self.menuBar()
        fileMenu = mb.addMenu('&File')
        actImport = QtGui.QAction('Import OBJ/STL/GLTF...', self)
        actExit = QtGui.QAction('Exit', self)
        actImport.triggered.connect(self._import_geometry); actExit.triggered.connect(self.close)
        fileMenu.addAction(actImport); fileMenu.addSeparator(); fileMenu.addAction(actExit)
        mb.addMenu('&Edit'); mb.addMenu('&View'); mb.addMenu('&Tools'); mb.addMenu('&Help')

    # -------- Actions --------
    def _show_demo(self):
        self.scene_model.clear()
        self.viewport.clear_scene()
        self.projectTree.clear()
        self._classByUid.clear()
        self.viewport.show_demo_box((3.0,3.0,3.0))
        self.infoLabel.setText('Demo cube — 3×3×3 m')

    def _import_geometry(self):
        dlg = QtWidgets.QFileDialog(self, 'Import Geometry', '', 'Meshes (*.obj *.stl *.ply *.glb *.gltf)')
        dlg.setFileMode(QtWidgets.QFileDialog.ExistingFile)
        if not dlg.exec(): return
        path = dlg.selectedFiles()[0]

        try:
            parts = load_scene(path)
            if not parts:
                QtWidgets.QMessageBox.information(self, 'Import', 'No geometry found.'); return

            # Reset
            self.scene_model.clear()
            self.viewport.clear_scene()
            self.projectTree.clear()
            self._classByUid.clear()

            # Add parts
            total_faces = 0; total_verts = 0
            for node in parts:
                self.scene_model.add_nodes([node])

                # color by current material (likely "(none)" at first)
                mat_name = self._assign.get_for_mesh(node.uid) or '(none)'
                rgba = color_for_material(mat_name)
                self.viewport.add_submesh(node.uid, node.geom, solid_rgba=rgba)

                st = geometry_stats(node.geom)
                total_faces += st['faces']; total_verts += st['verts']

                # Initially no class; fill column with "(unknown)"
                item = QtWidgets.QTreeWidgetItem([node.name, 'Mesh', '(unknown)', mat_name, str(st['faces']), str(st['verts']), node.uid])
                self.projectTree.addTopLevelItem(item)

            # Build environment from combined bounds if enabled
            if self.chkContain.isChecked():
                try:
                    all_bounds = np.array([n.geom.bounds for n in parts], dtype=float)
                    mins = all_bounds[:,0,:].min(axis=0); maxs = all_bounds[:,1,:].max(axis=0)
                    import trimesh
                    merged = trimesh.creation.box(extents=(maxs - mins))
                    merged.apply_translation((mins + maxs)/2.0)
                    mode = 'obb' if self.cmbMode.currentIndex() == 0 else 'aabb'
                    box = build_environment_box(merged, mode=mode, margin=float(self.marginSpin.value()))
                    self.viewport.show_environment_box_from_trimesh(box)
                except Exception:
                    self.viewport.clear_environment()
            else:
                self.viewport.clear_environment()

            # Select first, fit, info
            if self.projectTree.topLevelItemCount():
                self.projectTree.setCurrentItem(self.projectTree.topLevelItem(0))
            self.viewport.fit_view()
            self.infoLabel.setText(f'Loaded {self.projectTree.topLevelItemCount()} parts | Faces {total_faces}  Verts {total_verts}  | Materials assigned: {len(self._assign.by_mesh_uid)}')

        except Exception as e:
            QtWidgets.QMessageBox.critical(self, 'Import error', str(e))

    def _apply_units_to_display(self):
        self.viewport.fit_view()

    def _rebuild_env(self):
        if self.projectTree.topLevelItemCount() == 0:
            self.viewport.clear_environment(); return
        try:
            import trimesh
            parts = self.scene_model.nodes
            all_bounds = np.array([n.geom.bounds for n in parts], dtype=float)
            mins = all_bounds[:,0,:].min(axis=0); maxs = all_bounds[:,1,:].max(axis=0)
            merged = trimesh.creation.box(extents=(maxs - mins)); merged.apply_translation((mins + maxs)/2.0)
            if self.chkContain.isChecked():
                mode = 'obb' if self.cmbMode.currentIndex() == 0 else 'aabb'
                box = build_environment_box(merged, mode=mode, margin=float(self.marginSpin.value()))
                self.viewport.show_environment_box_from_trimesh(box)
            else:
                self.viewport.clear_environment()
            self.viewport.fit_view()
        except Exception:
            self.viewport.clear_environment()

    def _toggle_wire(self, on: bool):
        self.viewport.set_wire_visible(bool(on))

    def _toggle_solid(self, on: bool):
        self.viewport.set_solid_visible(bool(on))

    def _on_project_selection_changed(self):
        items = self.projectTree.selectedItems()
        uid = items[-1].text(6) if items else None
        self.viewport.highlight_uid(uid)

    # -------- Classifier hooks --------
    def _auto_classify(self):
        nodes = self.scene_model.nodes
        if not nodes:
            return
        self._classByUid = classify_parts(nodes)
        # Update tree
        for i in range(self.projectTree.topLevelItemCount()):
            it = self.projectTree.topLevelItem(i)
            uid = it.text(6)
            label, conf = self._classByUid.get(uid, ('(unknown)', 0.0))
            it.setText(2, f'{label} ({conf:.2f})')
        self.status.showMessage('Auto-classification complete.', 3000)

    def _apply_materials_by_class(self):
        if not self._classByUid:
            self._auto_classify()  # run first if not done
        count = 0
        for i in range(self.projectTree.topLevelItemCount()):
            it = self.projectTree.topLevelItem(i)
            uid = it.text(6)
            label_conf = self._classByUid.get(uid)
            if not label_conf:
                continue
            label = label_conf[0]
            mat = self._classToMat.get(label, '(none)')
            # Set assignment + color
            self._assign.set_for_mesh(uid, mat)
            it.setText(3, mat)
            rgba = color_for_material(mat)
            self.viewport.set_material_color(uid, rgba)
            count += 1
        self.status.showMessage(f'Applied materials by class to {count} part(s).', 3000)

    # -------- Materials assignment (manual) --------
    def _assign_material_to_selection(self, material_name: str):
        items = self.projectTree.selectedItems()
        if not items:
            QtWidgets.QMessageBox.information(self, 'Assign material', 'Select one or more parts in the Project tree first.')
            return
        for it in items:
            uid = it.text(6)
            self._assign.set_for_mesh(uid, material_name)
            it.setText(3, material_name)
            rgba = color_for_material(material_name)
            self.viewport.set_material_color(uid, rgba)
        self.status.showMessage(f"Assigned '{material_name}' to {len(items)} part(s).", 3000)
        self.infoLabel.setText(self.infoLabel.text().split('|')[0] + f' | Materials assigned: {len(self._assign.by_mesh_uid)}')


    # --- Acoustics integration: store nodes for IR ---
    def _set_scene_nodes_for_acoustics(self, nodes):
        try:
            self._scene_nodes_for_acoustics = list(nodes) if nodes else []
        except Exception:
            self._scene_nodes_for_acoustics = []
    def _auto_sr_from_bounds(self, parts):
        import numpy as np
        if not parts:
            return np.zeros(3), np.ones(3)
        b = _np.vstack([m.bounds for _,m in parts])
        bb_min = b[:,0,:].min(axis=0); bb_max = b[:,1,:].max(axis=0)
        ctr = 0.5*(bb_min + bb_max); ext = (bb_max - bb_min)
        src = ctr + _np.array([0.0, 0.0, 0.25*max(0.3, ext[2])])
        rec = ctr + _np.array([0.2*ext[0], -0.15*ext[1], 0.1*ext[2]])
        return src, rec

    def _material_assignments_for_parts(self, part_names):
        # Try to retrieve assignments from a Materials panel/state if available.
        # Fallback: 'default' for everything.
        assign = {}
        try:
            panel = getattr(self, "materialsPanel", None)
            if panel and hasattr(panel, "get_assignments"):
                assign = panel.get_assignments() or {}
        except Exception:
            pass
        # Normalize keys
        lower = { (k.lower() if isinstance(k,str) else k): v for k,v in assign.items() }
        out = {}
        for name in part_names:
            key = name if name in assign else name.lower()
            out[name] = lower.get(key, "default")
        return out

    def _material_db_from_library(self):
        # Try to pull from your materials library object if present.
        try:
            from atlas.io.materials import load_first_library
            lib = load_first_library(search_dir=r"C:\ATLAS\materials")
            if lib is not None:
                mats = {}
                for n in lib.names():
                    mats[n.lower()] = { str(int(b)): float(lib.get(n).alpha_at(b)) for b in lib.bands() }
                # ensure default
                if "default" not in mats and lib.names():
                    mats["default"] = { str(int(b)): float(lib.get(lib.names()[0]).alpha_at(b)) for b in lib.bands() }
                return mats
        except Exception as e:
            print("Material DB fallback:", e)
        # Fallback default
        return { "default": { "125":0.15,"250":0.15,"500":0.20,"1000":0.25,"2000":0.30,"4000":0.35 } }

    @QtCore.Slot(dict)
    def _run_acoustics_ir(self, cfg):
        try:
            nodes = getattr(self, "_scene_nodes_for_acoustics", [])
            if not nodes:
                QtWidgets.QMessageBox.warning(self, "Acoustics", "No parts loaded yet."); return
            parts = [ (n.name or f"Part", n.geom) for n in nodes ]
            names = [p[0] for p in parts]

            # Source/Receiver
            if cfg.get("auto", True):
                src, rec = self._auto_sr_from_bounds(parts)
                self.acousticsPanel.setSR(src, rec)
            else:
                src = _np.array(cfg.get("src",(0,0,0)), float)
                rec = _np.array(cfg.get("rec",(1,0,0)), float)

            # Materials
            assign = self._material_assignments_for_parts(names)
            mat_db = self._material_db_from_library()

            fs     = int(cfg.get("fs", 48000))
            tmax   = float(cfg.get("tmax", 2.0))
            rays   = int(cfg.get("rays", 80000))
            bounce = int(cfg.get("bounces", 8))

            ir, b = shoot_ir(parts, assign, mat_db, src, rec, fs=fs, t_max=tmax, n_rays=rays, max_bounces=bounce)

            # Save outputs
            import os, time, numpy as np
            outdir = r"C:\ATLAS\out_ir"; os.makedirs(outdir, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            if cfg.get("save_csv", True):
                _np.savetxt(os.path.join(outdir, f"ir_multiband_{stamp}.csv"), ir, delimiter=",")
            if cfg.get("save_wav", True):
                try:
                    import soundfile as sf
                    wav = (ir.sum(0) / (abs(ir.sum(0)).max()+1e-12)).astype(_np.float32)
                    sf.write(os.path.join(outdir, f"ir_{stamp}.wav"), wav, fs)
                except Exception as e:
                    print("WAV write failed:", e)

            QtWidgets.QMessageBox.information(self, "Acoustics", f"IR computed.\nFolder: {outdir}")
        except Exception as e:
            import traceback as _tb
            _tb.print_exc()
            QtWidgets.QMessageBox.critical(self, "Acoustics", f"Failed: {e}")

    # ===== Acoustics wiring =====
    def _install_acoustics_ui(self):
        try:
            self.acousticsDock = QtWidgets.QDockWidget("Acoustics", self)
            self.acousticsDock.setObjectName("AcousticsDock")
            self.acousticsPanel = AcousticsPanel(self.acousticsDock)
            self.acousticsDock.setWidget(self.acousticsPanel)
            self.addDockWidget(QtCore.Qt.RightDockWidgetArea, self.acousticsDock)
            self.acousticsPanel.runRequested.connect(self._run_acoustics_ir)
            # Menu action (Tools -> Acoustics…)
            mb = getattr(self, 'menuBar', lambda: None)() or getattr(self, 'menuBar', None)
            if callable(mb): mb = mb()
            if mb and hasattr(mb, 'addMenu'):
                tools = None
                for act in mb.actions():
                    if act.text().strip('&') in ('Tools','&Tools'):
                        tools = act.menu(); break
                if tools is None:
                    tools = mb.addMenu("&Tools")
                self.actAcoustics = tools.addAction("Acoustics…")
                self.actAcoustics.setShortcut("Ctrl+Shift+A")
                self.actAcoustics.triggered.connect(self._show_acoustics)
            else:
                # Fallback global shortcut even if menubar missing
                self._ac_shortcut = QtWidgets.QShortcut(QtGui.QKeySequence("Ctrl+Shift+A"), self)
                self._ac_shortcut.activated.connect(self._show_acoustics)
        except Exception as e:
            print("Acoustics UI install failed:", e)

    def _show_acoustics(self):
        try:
            if getattr(self, 'acousticsDock', None):
                self.acousticsDock.show()
                self.acousticsDock.raise_()
        except Exception as e:
            print("Acoustics show failed:", e)

    def _auto_sr_from_bounds(self, parts):
        import numpy as np
        if not parts:
            return np.zeros(3), np.ones(3)
        b = _np.vstack([m.bounds for _,m in parts])
        bb_min = b[:,0,:].min(axis=0); bb_max = b[:,1,:].max(axis=0)
        ctr = 0.5*(bb_min + bb_max); ext = (bb_max - bb_min)
        src = ctr + _np.array([0.0, 0.0, 0.25*max(0.3, ext[2])])
        rec = ctr + _np.array([0.2*ext[0], -0.15*ext[1], 0.1*ext[2]])
        return src, rec

    def _material_assignments_for_parts(self, part_names):
        assign = {}
        try:
            panel = getattr(self, "materialsPanel", None)
            if panel and hasattr(panel, "get_assignments"):
                assign = panel.get_assignments() or {}
        except Exception:
            pass
        lower = { (k.lower() if isinstance(k,str) else k): v for k,v in (assign or {}).items() }
        out = {}
        for name in part_names:
            key = name if name in assign else name.lower()
            out[name] = lower.get(key, "default")
        return out

    def _material_db_from_library(self):
        try:
            from atlas.io.materials import load_first_library
            lib = load_first_library(search_dir=r"C:\ATLAS\materials")
            if lib is not None:
                mats = {}
                for n in lib.names():
                    mats[n.lower()] = { str(int(b)): float(lib.get(n).alpha_at(b)) for b in lib.bands() }
                if "default" not in mats and lib.names():
                    mats["default"] = { str(int(b)): float(lib.get(lib.names()[0]).alpha_at(b)) for b in lib.bands() }
                return mats
        except Exception as e:
            print("Material DB fallback:", e)
        return { "default": { "125":0.15,"250":0.15,"500":0.20,"1000":0.25,"2000":0.30,"4000":0.35 } }

    @QtCore.Slot(dict)
    def _run_acoustics_ir(self, cfg):
        try:
            nodes = getattr(self, "_scene_nodes_for_acoustics", [])
            if not nodes:
                QtWidgets.QMessageBox.warning(self, "Acoustics", "No parts loaded yet."); return
            parts = [ (n.name or f"Part", n.geom) for n in nodes ]
            names = [p[0] for p in parts]
            if cfg.get("auto", True):
                src, rec = self._auto_sr_from_bounds(parts)
                try:
                    self.acousticsPanel.setSR(src, rec)
                except Exception:
                    pass
            else:
                src = _np.array(cfg.get("src",(0,0,0)), float)
                rec = _np.array(cfg.get("rec",(1,0,0)), float)
            assign = self._material_assignments_for_parts(names)
            mat_db = self._material_db_from_library()
            fs     = int(cfg.get("fs", 48000))
            tmax   = float(cfg.get("tmax", 2.0))
            rays   = int(cfg.get("rays", 80000))
            bounce = int(cfg.get("bounces", 8))
            ir, b = shoot_ir(parts, assign, mat_db, src, rec, fs=fs, t_max=tmax, n_rays=rays, max_bounces=bounce)
            import os, time
            outdir = r"C:\ATLAS\out_ir"; os.makedirs(outdir, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            if cfg.get("save_csv", True):
                _np.savetxt(os.path.join(outdir, f"ir_multiband_{stamp}.csv"), ir, delimiter=",")
            if cfg.get("save_wav", True):
                try:
                    import soundfile as sf
                    wav = (ir.sum(0) / (abs(ir.sum(0)).max()+1e-12)).astype(_np.float32)
                    sf.write(os.path.join(outdir, f"ir_{stamp}.wav"), wav, fs)
                except Exception as e:
                    print("WAV write failed:", e)
            QtWidgets.QMessageBox.information(self, "Acoustics", f"IR computed.\nFolder: {outdir}")
        except Exception as e:
            import traceback as _tb
            _tb.print_exc()
            QtWidgets.QMessageBox.critical(self, "Acoustics", f"Failed: {e}")






