import os
os.environ.setdefault("VISPY_USE_APP", "pyside6")
os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "1")

from vispy import app, scene
from vispy.visuals.transforms import MatrixTransform

def create_canvas():
    canvas = scene.SceneCanvas(title="ATLAS — VisPy View", keys="interactive",
                               size=(1000, 700), bgcolor="#101418", show=False)
    view = canvas.central_widget.add_view()
    view.camera = "turntable"  # LMB rotate, RMB pan, wheel zoom

    # Helpers
    scene.visuals.XYZAxis(parent=view.scene)
    grid = scene.visuals.GridLines(parent=view.scene)
    grid.set_gl_state(depth_test=True)

    # A demo object
    box = scene.visuals.Box(width=1.0, height=1.0, depth=1.0,
                            color=(0.2, 0.7, 1.0, 1.0),
                            edge_color="white", parent=view.scene)
    box.transform = MatrixTransform()

    # Simple animation to prove the render loop
    def _tick(_):
        box.transform.rotate(0.5, (0, 0, 1))
        box.transform.rotate(0.25, (1, 0, 0))

    timer = app.Timer(interval=1/60, connect=_tick, start=True)
    return canvas

