from __future__ import annotations
from typing import List, Tuple
import numpy as np
import trimesh

def _pca_frame(V: np.ndarray):
    V = np.asarray(V, dtype=np.float64)
    mu = V.mean(axis=0)
    X  = V - mu
    # PCA via SVD
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    R = Vt
    if np.linalg.det(R) < 0:
        R[2] *= -1.0
    return mu, R

def _sub_from_faces(mesh: trimesh.Trimesh, idx):
    if idx is None: return None
    idx = np.asarray(idx, dtype=int)
    if idx.size < 5: return None
    try:
        subs = mesh.submeshes([idx.tolist()], append=True, repair=False)
        m = subs[0] if isinstance(subs, list) and subs else subs
        if isinstance(m, trimesh.Trimesh) and len(m.faces) >= 5:
            return m
    except Exception:
        pass
    return None

def forced_room_partition(mesh: trimesh.Trimesh) -> List[Tuple[str, trimesh.Trimesh]]:
    """
    Deterministic split: project to PCA room frame, then assign each face centroid
    to the nearest AABB plane (±X, ±Y, ±Z). Labels:
      Z- : Floor,  Z+ : Ceiling,  X- : Wall_West, X+ : Wall_East,  Y- : Wall_South, Y+ : Wall_North
    This guarantees multiple parts unless the mesh is extremely degenerate.
    """
    if len(mesh.faces) == 0:
        return []
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    tris     = V[F]                              # (nF,3,3)
    centers  = tris.mean(axis=1)                 # (nF,3)

    mu, R = _pca_frame(V)
    C = (centers - mu) @ R.T                     # centroids in PCA frame

    mins = C.min(axis=0); maxs = C.max(axis=0)

    # Distances to 6 planes of the PCA AABB
    dx_min = np.abs(C[:,0] - mins[0])   # -> Wall_West
    dx_max = np.abs(C[:,0] - maxs[0])   # -> Wall_East
    dy_min = np.abs(C[:,1] - mins[1])   # -> Wall_South
    dy_max = np.abs(C[:,1] - maxs[1])   # -> Wall_North
    dz_min = np.abs(C[:,2] - mins[2])   # -> Floor
    dz_max = np.abs(C[:,2] - maxs[2])   # -> Ceiling

    D = np.stack([dz_min, dz_max, dx_min, dx_max, dy_min, dy_max], axis=1)
    bucket = np.argmin(D, axis=1)  # 0..5

    # Face indices per bucket
    idxs = [np.nonzero(bucket == k)[0] for k in range(6)]

    # Build meshes
    labels = ["Floor", "Ceiling", "Wall_West", "Wall_East", "Wall_South", "Wall_North"]
    parts: List[Tuple[str, trimesh.Trimesh]] = []
    for lab, idc in zip(labels, idxs):
        m = _sub_from_faces(mesh, idc)
        if m is not None:
            parts.append((lab, m))

    # Safety: if everything collapsed to one bucket, split that bucket by the longer lateral axis
    if len(parts) <= 1:
        # choose the bucket with max faces
        sizes = [len(idc) for idc in idxs]
        k = int(np.argmax(sizes))
        idc = idxs[k]
        if idc.size >= 10:
            # split by sign of centered X or Y (pick axis with larger extent)
            extent = maxs - mins
            axis = 0 if extent[0] >= extent[1] else 1  # 0:X, 1:Y
            cut  = (mins[axis] + maxs[axis]) * 0.5
            sideA = idc[np.nonzero(C[idc, axis] <= cut)[0]]
            sideB = idc[np.nonzero(C[idc, axis] >  cut)[0]]
            mA = _sub_from_faces(mesh, sideA)
            mB = _sub_from_faces(mesh, sideB)
            parts = []
            if mA is not None: parts.append((f"{labels[k]}_A", mA))
            if mB is not None: parts.append((f"{labels[k]}_B", mB))

    return parts
