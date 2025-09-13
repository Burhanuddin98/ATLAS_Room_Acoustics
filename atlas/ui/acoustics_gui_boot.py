from __future__ import annotations
from PySide6 import QtCore, QtWidgets, QtGui
import numpy as _np

def _parts_from_win(win):
    nodes = getattr(win, "_scene_nodes_for_acoustics", None)
    if nodes:
        return [(getattr(n, "name", "Part") or "Part", getattr(n, "geom", None)) for n in nodes if getattr(n, "geom", None) is not None]
    return []

def _auto_sr(parts):
    if not parts: return _np.zeros(3), _np.ones(3)
    b = _np.vstack([m.bounds for _, m in parts])
    bb_min = b[:,0,:].min(0); bb_max = b[:,1,:].max(0)
    ctr = 0.5*(bb_min + bb_max); ext = (bb_max - bb_min)
    src = ctr + _np.array([0.0, 0.0, 0.25*max(0.3, float(ext[2]))])
    rec = ctr + _np.array([0.2*float(ext[0]), -0.15*float(ext[1]), 0.1*float(ext[2])])
    return src, rec

def _material_db():
    try:
        from atlas.io.materials import load_first_library
        lib = load_first_library(search_dir=r"C:\\ATLAS\\materials")
        if lib is not None:
            mats = {}
            for n in lib.names():
                mats[n.lower()] = { str(int(b)): float(lib.get(n).alpha_at(b)) for b in lib.bands() }
            if "default" not in mats and lib.names():
                mats["default"] = { str(int(b)): float(lib.get(lib.names()[0]).alpha_at(b)) for b in lib.bands() }
            return mats
    except Exception as e:
        print("ACOUSTICS: material DB fallback:", e)
    return { "default": { "125":0.15,"250":0.15,"500":0.20,"1000":0.25,"2000":0.30,"4000":0.35 } }

def _assign_from_win(win, names):
    assign = {}
    try:
        panel = getattr(win, "materialsPanel", None)
        if panel and hasattr(panel, "get_assignments"):
            assign = panel.get_assignments() or {}
    except Exception:
        pass
    low = { (k.lower() if isinstance(k,str) else k): v for k,v in (assign or {}).items() }
    return { n: low.get(n, low.get(n.lower(), "default")) for n in names }

def _run_ir(win, auto=True):
    try:
        from atlas.acoustics.rt_core import shoot_ir
    except Exception as e:
        QtWidgets.QMessageBox.critical(win, "Acoustics", f"Core missing: {e}")
        return
    parts = _parts_from_win(win)
    if not parts:
        QtWidgets.QMessageBox.warning(win, "Acoustics", "No parts available. Load a scene first.")
        return
    if auto:
        src, rec = _auto_sr(parts)
        try:
            pnl = getattr(win, "acousticsPanel", None)
            if pnl and hasattr(pnl, "setSR"): pnl.setSR(src, rec)
        except Exception: pass
    else:
        src = getattr(win, "_ac_src", _np.zeros(3))
        rec = getattr(win, "_ac_rec", _np.ones(3))
    names = [p[0] for p in parts]
    assign = _assign_from_win(win, names)
    mat_db = _material_db()
    fs, tmax, rays, bounces = 48000, 2.0, 80000, 8
    ir, bands = shoot_ir(parts, assign, mat_db, src, rec, fs=fs, t_max=tmax, n_rays=rays, max_bounces=bounces)
    import os, time
    out = "C:\\ATLAS\\out_ir"; os.makedirs(out, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    try:
        import soundfile as sf
        wav = (ir.sum(0) / (abs(ir.sum(0)).max()+1e-12)).astype(_np.float32)
        sf.write(os.path.join(out, f"ir_{stamp}.wav"), wav, fs)
    except Exception as e:
        print("ACOUSTICS: WAV write failed:", e)
    _np.savetxt(os.path.join(out, f"ir_multiband_{stamp}.csv"), ir, delimiter=",")
    QtWidgets.QMessageBox.information(win, "Acoustics", f"IR computed.\nFolder: {out}")

def _ensure_panel(win):
    # Use your full panel if present, else create a minimal one
    try:
        from atlas.ui.acoustics_panel import AcousticsPanel
        pnl = AcousticsPanel(win)
        pnl.runRequested.connect(lambda cfg: _run_ir(win, auto=cfg.get("auto", True)))
        return pnl
    except Exception:
        # Minimal “Run IR (Auto)” panel
        class _Mini(QtWidgets.QWidget):
            runRequested = QtCore.Signal(dict)
            def __init__(self, parent=None):
                super().__init__(parent)
                b = QtWidgets.QPushButton("Run IR (Auto)")
                b.clicked.connect(lambda: self.runRequested.emit({"auto": True}))
                l = QtWidgets.QVBoxLayout(self); l.addWidget(b); l.addStretch(1)
        pnl = _Mini(win)
        pnl.runRequested.connect(lambda cfg: _run_ir(win, auto=True))
        return pnl

def install_toolbar(win):
    print("ACOUSTICS: installing toolbar + dock…")
    # Dock + panel
    if not getattr(win, "acousticsDock", None):
        dock = QtWidgets.QDockWidget("Acoustics", win)
        dock.setObjectName("AcousticsDock")
        pnl = _ensure_panel(win)
        dock.setWidget(pnl)
        win.addDockWidget(QtCore.Qt.RightDockWidgetArea, dock)
        win.acousticsDock = dock
        win.acousticsPanel = pnl
        dock.show()
        dock.raise_()

    # Toolbar (always visible)
    tb = getattr(win, "_ac_tb", None)
    if tb is None and hasattr(win, "addToolBar"):
        tb = win.addToolBar("Acoustics")
        tb.setObjectName("AcousticsToolBar")
        win._ac_tb = tb
    if tb:
        # Clear duplicates
        for act in list(tb.actions()):
            if act.text() in ("Open Acoustics", "Run IR (Auto)"):
                tb.removeAction(act)
        openAct = QtGui.QAction("Open Acoustics", win)
        openAct.setToolTip("Show the Acoustics dock")
        openAct.triggered.connect(lambda: (win.acousticsDock.show(), win.acousticsDock.raise_()))
        runAct = QtGui.QAction("Run IR (Auto)", win)
        runAct.setToolTip("Compute impulse response")
        runAct.triggered.connect(lambda: _run_ir(win, auto=True))
        tb.addAction(openAct)
        tb.addAction(runAct)

    # Global hotkeys
    try:
        QtWidgets.QShortcut(QtGui.QKeySequence("Ctrl+Shift+A"), win).activated.connect(
            lambda: (win.acousticsDock.show(), win.acousticsDock.raise_()))
        QtWidgets.QShortcut(QtGui.QKeySequence("Ctrl+Shift+R"), win).activated.connect(
            lambda: _run_ir(win, auto=True))
    except Exception as e:
        print("ACOUSTICS: shortcuts failed:", e)

    # Status hint
    try:
        win.statusBar().showMessage("Acoustics ready: toolbar on top | Ctrl+Shift+A (dock) | Ctrl+Shift+R (run)", 7000)
    except Exception:
        pass
    print("ACOUSTICS: toolbar + dock installed.")
