from __future__ import annotations
import numpy as np
from PySide6 import QtWidgets
from vispy import app as vispy_app
from vispy import scene
from vispy.scene import visuals

vispy_app.use_app('pyside6')

_WIRE_NORMAL = (0.0, 1.0, 0.0, 1.0)   # neon green
_WIRE_HILITE = (1.0, 1.0, 0.2, 1.0)   # yellow for selection
_ENV_COLOR   = (0.0, 0.8, 1.0, 1.0)   # cyan env wire

class VispyViewport(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.canvas = scene.SceneCanvas(keys=None, bgcolor='black', size=(980, 700), show=False)
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = 'turntable'
        self.view.camera.fov = 45
        self.view.camera.distance = 6.0

        self.grid = visuals.GridLines(color=(0.25,0.25,0.25,1.0))
        self.view.add(self.grid)
        self.axes = visuals.XYZAxis(parent=self.view.scene)

        # uid -> {'wire':Line, 'solid':Mesh}
        self._visuals = {}
        self._env = None

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0,0,0,0)
        lay.addWidget(self.canvas.native)

    # ---------- Scene ----------
    def clear_scene(self):
        for rec in self._visuals.values():
            if rec.get('wire'):  rec['wire'].parent  = None
            if rec.get('solid'): rec['solid'].parent = None
        self._visuals.clear()
        self.clear_environment()

    def add_submesh(self, uid: str, geom, solid_rgba=(0.0,1.0,0.0,0.3)):
        V = np.asarray(geom.vertices, dtype=np.float32)
        F = np.asarray(geom.faces, dtype=np.uint32)
        edges = geom.edges_unique
        pos = V[edges.reshape(-1)]
        connect = np.arange(pos.shape[0], dtype=np.int32).reshape(-1, 2)
        wire = visuals.Line(pos=pos, connect=connect, color=_WIRE_NORMAL, method='gl', width=1.0, parent=self.view.scene)
        solid = None
        if V.size and F.size:
            solid = visuals.Mesh(vertices=V, faces=F, color=solid_rgba, shading='smooth', parent=self.view.scene)
        self._visuals[uid] = {'wire': wire, 'solid': solid}

    def set_material_color(self, uid: str, rgba):
        rec = self._visuals.get(uid)
        if not rec: return
        if rec.get('solid'):
            rec['solid'].set_data(color=rgba)

    def set_wire_visible(self, on: bool):
        for rec in self._visuals.values():
            if rec.get('wire'):
                rec['wire'].visible = bool(on)

    def set_solid_visible(self, on: bool):
        for rec in self._visuals.values():
            if rec.get('solid'):
                rec['solid'].visible = bool(on)

    def highlight_uid(self, uid: str | None):
        for k, rec in self._visuals.items():
            wire = rec.get('wire')
            if wire:
                wire.set_data(color=_WIRE_HILITE if k == uid else _WIRE_NORMAL)

    # ---------- Environment ----------
    def clear_environment(self):
        if self._env is not None:
            self._env.parent = None
            self._env = None

    def show_environment_box_from_trimesh(self, box_mesh):
        V = np.asarray(box_mesh.vertices, dtype=np.float32)
        edges = box_mesh.edges_unique
        pos = V[edges.reshape(-1)]
        connect = np.arange(pos.shape[0], dtype=np.int32).reshape(-1, 2)
        if self._env is None:
            self._env = visuals.Line(pos=pos, connect=connect, color=_ENV_COLOR, method='gl', width=1.0, parent=self.view.scene)
        else:
            self._env.set_data(pos=pos, connect=connect, color=_ENV_COLOR, width=1.0)

    # ---------- Camera ----------
    def fit_view(self):
        pts = []
        for rec in self._visuals.values():
            w = rec.get('wire'); s = rec.get('solid')
            if w is not None and getattr(w, 'pos', None) is not None:
                pts.append(np.asarray(w.pos))
            elif s is not None and getattr(s, 'mesh_data', None) is not None:
                pts.append(np.asarray(s.mesh_data.get_vertices()))
        if self._env is not None and getattr(self._env, 'pos', None) is not None:
            pts.append(np.asarray(self._env.pos))
        if not pts:
            return
        pos = np.concatenate(pts, axis=0)
        center = pos.mean(axis=0)
        size = (pos.max(axis=0) - pos.min(axis=0)).max()
        self.view.camera.center = center
        self.view.camera.distance = max(3.0, float(size) * 1.2)

    def snap_camera(self, view: str):
        v = (view or '').lower()
        cam = self.view.camera
        if v == 'top':
            cam.elevation = 90; cam.azimuth = 0
        elif v == 'front':
            cam.elevation = 0; cam.azimuth = 0
        elif v == 'right':
            cam.elevation = 0; cam.azimuth = 90
        else:
            cam.elevation = 30; cam.azimuth = 45

    # ---------- Demo ----------
    def show_demo_box(self, extents=(2.0,2.0,2.0)):
        import trimesh
        self.clear_scene()
        m = trimesh.creation.box(extents=extents)
        self.add_submesh('DEMO', m, solid_rgba=(0.0,1.0,0.0,0.3))
        self.fit_view()
