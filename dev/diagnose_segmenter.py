import sys, os
import importlib
from tkinter import Tk, filedialog
import trimesh

# pick a file
Tk().withdraw()
path = filedialog.askopenfilename(title="Pick a mesh", filetypes=[("Meshes","*.obj *.stl *.ply *.glb *.gltf")])
if not path:
    print("No file chosen."); sys.exit(0)

# direct-call the segmenter (bypasses UI/loader)
seg = importlib.import_module("atlas.analysis.segment_adaptive")
print("Using segmenter:", seg.__file__)
m = trimesh.load(path, force="mesh")
parts = seg.segment_welded_room(m, force_room6=True, log=True)
print(f"segment_welded_room('{os.path.basename(path)}') -> {len(parts)} part(s)")
for p in parts:
    print(f" - {p.name}: faces={len(p.mesh.faces)}")
