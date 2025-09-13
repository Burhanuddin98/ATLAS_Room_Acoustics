import sys, os
import importlib
from tkinter import Tk, filedialog

# pick a file
Tk().withdraw()
path = filedialog.askopenfilename(title="Pick a mesh", filetypes=[("Meshes","*.obj *.stl *.ply *.glb *.gltf")])
if not path:
    print("No file chosen."); sys.exit(0)

# import loader
g = importlib.import_module("atlas.io.geometry")
print("Using loader:", g.__file__)
parts = g.load_scene(path)
print(f"load_scene('{os.path.basename(path)}') -> {len(parts)} part(s)")
for p in parts:
    name = getattr(p, "name", "?")
    geom = getattr(p, "geom", None)
    faces = len(geom.faces) if geom is not None else -1
    print(f" - {name}: faces={faces}")
