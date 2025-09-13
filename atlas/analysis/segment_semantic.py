from __future__ import annotations
from typing import List, Tuple
import numpy as np
import trimesh

def _pca_room_frame(vertices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (mean, R) where R rotates vertices into a right-handed PCA frame.
    """
    V = np.asarray(vertices, dtype=np.float64)
    mu = V.mean(axis=0)
    X = V - mu
    # SVD for PCA
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    R = Vt  # rows are principal directions
    # ensure right-handed
    if np.linalg.det(R) < 0:
        R[2] *= -1.0
    return mu, R

def _sub_from_faces(mesh: trimesh.Trimesh, idx: np.ndarray):
    if idx is None or idx.size < 5:
        return None
    try:
        subs = mesh.submeshes([idx.tolist()], append=True, repair=False)
        m = subs[0] if isinstance(subs, list) and subs else subs
        if isinstance(m, trimesh.Trimesh) and len(m.faces) >= 5:
            return m
    except Exception:
        pass
    return None

def semantic_split_room_aligned(mesh: trimesh.Trimesh) -> List[Tuple[str, trimesh.Trimesh]]:
    """
    PCA-align the mesh to its room frame, then split faces into:
      Floor, Ceiling, Wall_North/South/East/West, Horizontal (other slabs)
    Always returns as many non-empty parts as possible.
    """
    if len(mesh.faces) == 0:
        return []

    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)

    mu, R = _pca_room_frame(V)

    # Rotate centroids and normals into PCA frame (no in-place geometry change)
    tris = V[F]                                  # (nF,3,3)
    centers = tris.mean(axis=1)                  # (nF,3)
    centers_pca = (centers - mu) @ R.T           # (nF,3)

    fn = np.asarray(mesh.face_normals, dtype=np.float64)
    fn_pca = fn @ R.T

    # Axis-aligned bounds in PCA frame
    mins = centers_pca.min(axis=0)
    maxs = centers_pca.max(axis=0)
    ext = maxs - mins
    if not np.all(np.isfinite(ext)) or (ext <= 0).any():
        # Fallback to mesh bounds if centroids are degenerate
        b = mesh.bounds
        mins = (b[0] - mu) @ R.T
        maxs = (b[1] - mu) @ R.T
        ext = maxs - mins

    # Horizontal vs vertical by PCA Z component of normals
    hz = np.abs(fn_pca[:,2])
    horiz_idx = np.nonzero(hz > 0.8)[0]
    vert_idx  = np.nonzero(hz <= 0.8)[0]

    parts: List[Tuple[str, trimesh.Trimesh]] = []

    # ---- Floors & ceilings by Z-bands (bottom/top 20%) ----
    if horiz_idx.size:
        zc = centers_pca[horiz_idx, 2]
        zmin, zmax = zc.min(), zc.max()
        H = max(zmax - zmin, 1e-9)
        floor_faces   = horiz_idx[np.nonzero(zc < zmin + 0.20 * H)[0]]
        ceiling_faces = horiz_idx[np.nonzero(zc > zmax - 0.20 * H)[0]]
        other_h       = np.setdiff1d(horiz_idx, np.r_[floor_faces, ceiling_faces], assume_unique=False)

        m = _sub_from_faces(mesh, floor_faces);   parts += [("Floor", m)]   if m is not None else []
        m = _sub_from_faces(mesh, ceiling_faces); parts += [("Ceiling", m)] if m is not None else []
        m = _sub_from_faces(mesh, other_h);       parts += [("Horizontal", m)] if m is not None else []

    # ---- Walls: assign by nearest side of the PCA-aligned AABB ----
    if vert_idx.size:
        c = centers_pca[vert_idx]  # (nV,3)
        # distances to each side
        dx_min = np.abs(c[:,0] - mins[0])
        dx_max = np.abs(c[:,0] - maxs[0])
        dy_min = np.abs(c[:,1] - mins[1])
        dy_max = np.abs(c[:,1] - maxs[1])

        # choose side with smallest distance
        # 0: -X (West), 1: +X (East), 2: -Y (South), 3: +Y (North)
        dstack = np.stack([dx_min, dx_max, dy_min, dy_max], axis=1)
        side = np.argmin(dstack, axis=1)

        west  = vert_idx[np.nonzero(side == 0)[0]]
        east  = vert_idx[np.nonzero(side == 1)[0]]
        south = vert_idx[np.nonzero(side == 2)[0]]
        north = vert_idx[np.nonzero(side == 3)[0]]

        m = _sub_from_faces(mesh, north); parts += [("Wall_North", m)] if m is not None else []
        m = _sub_from_faces(mesh, south); parts += [("Wall_South", m)] if m is not None else []
        m = _sub_from_faces(mesh, east ); parts += [("Wall_East",  m)] if m is not None else []
        m = _sub_from_faces(mesh, west ); parts += [("Wall_West",  m)] if m is not None else []

    # Drop parts that are vanishingly small (<= 0.5% of max area)
    if parts:
        areas = np.array([float(p[1].area) for p in parts], dtype=float)
        Amax = max(areas.max(), 1e-9)
        keep = [i for i,a in enumerate(areas) if a >= 0.005 * Amax]
        parts = [parts[i] for i in keep] if keep else parts[:1]

    return parts
