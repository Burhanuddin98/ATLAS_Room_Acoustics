# -*- coding: utf-8 -*-
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import os, io, time
import numpy as np
import trimesh

# -------- Logging (optional via ATLAS_SEGMENT_LOG=1) --------
def _log_setup():
    try:
        from pathlib import Path
        root = Path(__file__).resolve().parents[2]
        logdir = Path(os.environ.get("ATLAS_LOG_DIR", str(root / "logs")))
        logdir.mkdir(parents=True, exist_ok=True)
        return str(logdir / "segmentation.txt")
    except Exception:
        return None

LOG_ON = os.environ.get("ATLAS_SEGMENT_LOG", "0").lower() not in ("", "0", "false", "no")
LOG_FILE = _log_setup()

def _log(msg: str) -> None:
    if not LOG_ON or not LOG_FILE: return
    try:
        with io.open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(msg.rstrip() + "\n")
    except Exception:
        pass

@dataclass
class Part:
    name: str
    mesh: trimesh.Trimesh
    face_indices: np.ndarray

_RNG = np.random.RandomState(42)

# -------- Helpers --------
def _pca_frame(verts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    V = np.asarray(verts, dtype=np.float64)
    mu = V.mean(axis=0)
    X  = V - mu
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    R = Vt
    if np.linalg.det(R) < 0:
        R[2] *= -1.0
    return mu, R

def _face_centers_areas(mesh: trimesh.Trimesh) -> Tuple[np.ndarray, np.ndarray]:
    V = mesh.vertices; F = mesh.faces
    tri = V[F]
    C = tri.mean(axis=1)
    e1 = tri[:,1]-tri[:,0]; e2 = tri[:,2]-tri[:,0]
    A = 0.5*np.linalg.norm(np.cross(e1,e2), axis=1)
    return C, A

def _sub_from_faces(mesh: trimesh.Trimesh, idx: np.ndarray) -> Optional[trimesh.Trimesh]:
    """Manual submesh builder (robust for STL/OBJ/GLB)."""
    if idx is None: 
        return None
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size == 0:
        return None
    faces_sel = mesh.faces[idx]
    verts_idx = np.unique(faces_sel.reshape(-1))
    inv = -np.ones(int(verts_idx.max()) + 1, dtype=np.int64)
    inv[verts_idx] = np.arange(verts_idx.size, dtype=np.int64)
    faces_remap = inv[faces_sel]
    verts_new = mesh.vertices[verts_idx]
    try:
        sub = trimesh.Trimesh(vertices=verts_new, faces=faces_remap, process=False)
        if len(sub.faces) > 0:
            return sub
    except Exception:
        pass
    return None

def _kmeans_np(X: np.ndarray, k: int, iters: int = 40, min_size: int = 1) -> np.ndarray:
    n = X.shape[0]
    if n == 0 or k <= 1: return np.zeros(n, dtype=int)
    centers = np.empty((k, X.shape[1]), dtype=float)
    i0 = _RNG.randint(0, n); centers[0] = X[i0]
    d2 = ((X-centers[0])**2).sum(axis=1)
    for j in range(1, k):
        p = d2 / (d2.sum() + 1e-12)
        centers[j] = X[_RNG.choice(n, p=p)]
        d2 = np.minimum(d2, ((X-centers[j])**2).sum(axis=1))
    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        dist = ((X[:,None,:]-centers[None,:,:])**2).sum(axis=2)
        new = np.argmin(dist, axis=1)
        if np.array_equal(new, labels): break
        labels = new
        for j in range(k):
            m = labels==j
            if m.any(): centers[j] = X[m].mean(axis=0)
    if min_size > 1:
        for j in range(k):
            m = labels==j
            if m.sum() < min_size:
                big = [t for t in range(k) if (labels==t).sum() >= min_size]
                if not big:
                    labels[:] = 0; break
                d = [np.linalg.norm(centers[t]-centers[j]) for t in big]
                labels[m] = big[int(np.argmin(d))]
    return labels

def _cluster_objects_from_remainder(mesh: trimesh.Trimesh, C: np.ndarray, face_indices: np.ndarray,
                                    max_objects:int=12, min_faces:int=200) -> List[Part]:
    """Cluster leftover faces into fixtures/objects via K-Means on PCA coords."""
    if face_indices is None or face_indices.size == 0:
        return []
    X = C[face_indices]
    n = len(face_indices)
    if n < max(50, min_faces):
        sub = _sub_from_faces(mesh, face_indices)
        return [Part(name="Object_1", mesh=sub, face_indices=face_indices)] if sub is not None else []
    # choose K ~ one object per ~15k faces, up to max_objects
    K = int(max(2, min(max_objects, np.ceil(n / 15000.0))))
    labs = _kmeans_np(X, k=K, iters=50, min_size=max(50, n//(K*25)))
    parts: List[Part] = []
    for k in np.unique(labs):
        idx = face_indices[labs == k]
        if idx.size < min_faces:
            continue
        sub = _sub_from_faces(mesh, idx)
        if sub is not None:
            parts.append(Part(name=f"Object_{len(parts)+1}", mesh=sub, face_indices=idx))
    if not parts:
        sizes = [(labs==k).sum() for k in np.unique(labs)]
        kmax = int(np.unique(labs)[int(np.argmax(sizes))])
        idx = face_indices[labs==kmax]
        sub = _sub_from_faces(mesh, idx)
        if sub is not None:
            parts.append(Part(name="Object_1", mesh=sub, face_indices=idx))
    return parts

# -------- Main splitter --------
def segment_welded_room(mesh: trimesh.Trimesh,
                        force_room6: bool = False,
                        log: Optional[bool] = None) -> List[Part]:
    """
    Deterministic splitter for welded rooms.
    - Always computes PCA frame and assigns faces to 6 PCA-AABB planes.
    - If force_room6=True: emits the 6 buckets (non-empty), guaranteeing >=4 by bisecting the largest.
    - If ATLAS_SEGMENT_OBJECTS=1: clusters leftover faces into Object_i parts (fixtures).
    """
    t0 = time.time()
    if len(mesh.faces) == 0: 
        return []

    Cw, Af = _face_centers_areas(mesh)
    mu, R  = _pca_frame(mesh.vertices)
    C = (Cw - mu) @ R.T

    mins = C.min(axis=0); maxs = C.max(axis=0); ext = maxs - mins + 1e-12
    # distances to 6 planes: X-, X+, Y-, Y+, Z-, Z+
    D = np.stack([
        np.abs(C[:,0]-mins[0]), np.abs(C[:,0]-maxs[0]),
        np.abs(C[:,1]-mins[1]), np.abs(C[:,1]-maxs[1]),
        np.abs(C[:,2]-mins[2]), np.abs(C[:,2]-maxs[2]),
    ], axis=1)
    labels6 = ["Wall_West","Wall_East","Wall_South","Wall_North","Floor","Ceiling"]
    nearest = np.argmin(D, axis=1)

    use_objects = os.environ.get("ATLAS_SEGMENT_OBJECTS","0").lower() not in ("","0","false","no")

    # FORCE: no pruning/merging — just emit buckets
    if force_room6:
        parts: List[Part] = []
        chosen_mask = np.zeros(len(C), dtype=bool)
        for j, name in enumerate(labels6):
            idx = np.nonzero(nearest==j)[0]
            m = _sub_from_faces(mesh, idx)
            if m is not None and len(m.faces) > 0:
                parts.append(Part(name=name, mesh=m, face_indices=idx))
                chosen_mask[idx] = True

        # Guarantee >=4 by splitting the largest bucket if needed
        if len(parts) < 4 and parts:
            sizes = [len(p.mesh.faces) for p in parts]
            k = int(np.argmax(sizes))
            idx = parts[k].face_indices
            X = C[idx]
            labs = _kmeans_np(X, k=2, iters=30, min_size=max(10, len(idx)//200))
            a = idx[labs==0]; b = idx[labs==1]
            pa = _sub_from_faces(mesh, a); pb = _sub_from_faces(mesh, b)
            base = parts[k].name
            parts.pop(k)
            if pa is not None: parts.append(Part(name=f"{base}_A", mesh=pa, face_indices=a))
            if pb is not None: parts.append(Part(name=f"{base}_B", mesh=pb, face_indices=b))

        # Fixtures / objects mode
        if use_objects:
            remainder = np.where(~chosen_mask)[0]
            objs = _cluster_objects_from_remainder(mesh, C, remainder,
                                                   max_objects=12,
                                                   min_faces=max(200, len(mesh.faces)//1000))
            parts.extend(objs)

        if (log if log is not None else LOG_ON):
            _log("=== ATLAS Force6 Segmentation ===")
            for p in parts: _log(f"  - {p.name}: faces={len(p.mesh.faces)} area={float(p.mesh.area):.6f}")
            _log("")
        return parts if parts else [Part(name="Whole", mesh=mesh.copy(), face_indices=np.arange(len(mesh.faces)))]

    # Non-force path: keep-by-area + optional KMeans on remainder
    areas = {j: float(Af[nearest==j].sum()) for j in range(6)}
    nz = [a for a in areas.values() if a>0]
    med = float(np.median(nz)) if nz else 0.0
    thr = max(1e-9, 0.10*med)
    keep = [j for j in range(6) if areas[j] >= thr] or [int(np.argmax([areas[j] for j in range(6)]))]
    assigned = np.zeros(len(C), dtype=bool)
    for j in keep: assigned[nearest==j] = True
    remainder = np.nonzero(~assigned)[0]

    parts: List[Part] = []
    for j in keep:
        idx = np.nonzero(nearest==j)[0]
        m = _sub_from_faces(mesh, idx)
        if m is not None: parts.append(Part(name=labels6[j], mesh=m, face_indices=idx))

    strong_axes = int((ext > 0.05*np.median(ext)).sum())
    if (len(parts) < 4) and (remainder.size >= 20) and (strong_axes >= 2):
        need = max(1, 4 - len(parts)); need = min(need, 3)
        X = C[remainder]
        min_faces = max(10, int(len(mesh.faces)//400))
        labs = _kmeans_np(X, k=need, iters=40, min_size=min_faces)
        for k in np.unique(labs):
            idx = remainder[labs==k]
            m = _sub_from_faces(mesh, idx)
            if m is not None:
                parts.append(Part(name=f"Cluster_{int(k)+1}", mesh=m, face_indices=idx))

    # Fixtures / objects mode on any leftover faces
    if use_objects:
        chosen = np.full(len(C), False, dtype=bool)
        for p in parts:
            chosen[p.face_indices] = True
        rem = np.where(~chosen)[0]
        objs = _cluster_objects_from_remainder(mesh, C, rem,
                                               max_objects=12,
                                               min_faces=max(200, len(mesh.faces)//1000))
        parts.extend(objs)

    if not parts:
        parts = [Part(name="Whole", mesh=mesh.copy(), face_indices=np.arange(len(mesh.faces), dtype=int))]

    if (log if log is not None else LOG_ON):
        _log("=== ATLAS Welded-Room Segmentation ===")
        for p in parts: _log(f"  - {p.name}: faces={len(p.mesh.faces)} area={float(p.mesh.area):.6f}")
        _log("")
    return parts
