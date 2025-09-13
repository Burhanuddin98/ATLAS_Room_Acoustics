import os, sys, numpy as np, trimesh

from numpy.linalg import svd

def pca_frame(V):
    mu = V.mean(axis=0)
    X  = V - mu
    U,S,Vt = svd(X, full_matrices=False)
    R = Vt
    if np.linalg.det(R) < 0:
        R[2] *= -1.0
    return mu, R

from tkinter import Tk, filedialog
Tk().withdraw()
path = filedialog.askopenfilename(title="Pick a mesh", filetypes=[("Meshes","*.obj *.stl *.ply *.glb *.gltf")])
if not path:
    print("No file."); sys.exit(0)

m = trimesh.load(path, force="mesh")
V = m.vertices; F = m.faces
C = V[F].mean(axis=1)

mu,R = pca_frame(V)
Cp = (C - mu) @ R.T
mins = Cp.min(axis=0); maxs = Cp.max(axis=0)
ext  = maxs - mins

print("Faces:", len(F), "Verts:", len(V))
print("AABB extents (world):", (m.bounds[1]-m.bounds[0]).tolist())
print("PCA extents:", ext.tolist())

D = np.stack([
    np.abs(Cp[:,0]-mins[0]), np.abs(Cp[:,0]-maxs[0]),
    np.abs(Cp[:,1]-mins[1]), np.abs(Cp[:,1]-maxs[1]),
    np.abs(Cp[:,2]-mins[2]), np.abs(Cp[:,2]-maxs[2]),
], axis=1)
nearest = np.argmin(D, axis=1)
labels = ["X-","X+","Y-","Y+","Z-","Z+"]

for j,lab in enumerate(labels):
    print(f"{lab} count:", int((nearest==j).sum()))
