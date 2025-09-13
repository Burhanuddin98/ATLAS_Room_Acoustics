# -*- coding: utf-8 -*-
from __future__ import annotations
import numpy as np, math
import trimesh
from dataclasses import dataclass
from typing import List, Optional, Tuple

@dataclass
class Part:
    name: str
    mesh: trimesh.Trimesh
    face_idx: np.ndarray

def _dual_graph(mesh: trimesh.Trimesh):
    adj = mesh.face_adjacency
    ang = mesh.face_adjacency_angles
    return adj, ang

def _otsu_threshold(values: np.ndarray, nbins: int = 64) -> float:
    v = np.clip(values, 0.0, math.pi)
    hist, edges = np.histogram(v, bins=nbins, range=(0.0, math.pi))
    w0 = np.cumsum(hist); w1 = (hist.sum() - w0)
    centers = (edges[:-1] + edges[1:]) * 0.5
    mu = np.cumsum(hist * centers)
    mu0 = mu / (w0 + 1e-12); mu1 = (mu[-1] - mu) / (w1 + 1e-12)
    between = w0 * w1 * (mu0 - mu1)**2
    k = int(np.argmax(between))
    return float((edges[k] + edges[k+1]) * 0.5)

def _regions_by_dihedral(mesh: trimesh.Trimesh, angle_thr_deg: Optional[float] = None,
                         min_faces_region: int = 200) -> List[np.ndarray]:
    adj, ang = _dual_graph(mesh)
    thr = math.radians(float(angle_thr_deg)) if angle_thr_deg is not None else _otsu_threshold(ang)
    keep = ang <= thr
    E = adj[keep]

    nF = len(mesh.faces)
    parent = np.arange(nF, dtype=np.int32)
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    def union(a,b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[rb] = ra

    for a,b in E:
        union(int(a), int(b))

    roots = np.array([find(i) for i in range(nF)], dtype=np.int32)
    labs, inv = np.unique(roots, return_inverse=True)
    buckets = [np.nonzero(inv == j)[0] for j in range(labs.size)]

    big  = [b for b in buckets if b.size >= min_faces_region]
    small= [b for b in buckets if b.size <  min_faces_region]
    if not big:
        return [np.arange(nF, dtype=np.int32)]
    if small:
        triC = mesh.triangles_center
        bigC = [triC[b].mean(axis=0) for b in big]
        for s in small:
            c = triC[s].mean(axis=0)
            k = int(np.argmin([np.linalg.norm(c - bc) for bc in bigC]))
            big[k] = np.concatenate([big[k], s])
    return big

def _submesh_from_faces(mesh: trimesh.Trimesh, faces_idx: np.ndarray) -> trimesh.Trimesh:
    faces_idx = np.asarray(faces_idx, dtype=np.int64)
    tri = mesh.faces[faces_idx]
    vids = np.unique(tri)
    remap = -np.ones(int(vids.max())+1, dtype=np.int64)
    remap[vids] = np.arange(vids.size, dtype=np.int64)
    tri2 = remap[tri]
    verts = mesh.vertices[vids]
    return trimesh.Trimesh(vertices=verts, faces=tri2, process=False)

def _build_rag(mesh: trimesh.Trimesh, regions: List[np.ndarray]):
    nR = len(regions)
    if nR <= 1:
        return np.empty((0,2), dtype=np.int32), np.empty((0,), dtype=float)
    rid = -np.ones(len(mesh.faces), dtype=np.int32)
    for i, r in enumerate(regions):
        rid[r] = i
    adj, ang = _dual_graph(mesh)
    mask = rid[adj[:,0]] != rid[adj[:,1]]
    if not mask.any():
        return np.empty((0,2), dtype=np.int32), np.empty((0,), dtype=float)
    A = adj[mask]
    u = np.minimum(rid[A[:,0]], rid[A[:,1]])
    v = np.maximum(rid[A[:,0]], rid[A[:,1]])
    pairs = np.stack([u,v], axis=1)
    uniq, inv = np.unique(pairs, axis=0, return_inverse=True)
    bAng = np.zeros(uniq.shape[0], dtype=float)
    cnts = np.zeros(uniq.shape[0], dtype=int)
    ang_b = ang[mask]
    for iEdge, idx in enumerate(inv):
        bAng[idx] += ang_b[iEdge]
        cnts[idx] += 1
    bAng = bAng / np.maximum(cnts, 1)
    return uniq.astype(np.int32), bAng

def _spectral_merge(mesh: trimesh.Trimesh, regions: List[np.ndarray], target_k: Optional[int] = None) -> List[np.ndarray]:
    if len(regions) <= 1:
        return regions
    pairs, bAng = _build_rag(mesh, regions)
    nR = len(regions)
    if pairs.shape[0] == 0:
        return regions

    triC = mesh.triangles_center
    Rcent = np.array([triC[r].mean(axis=0) for r in regions])
    d = np.linalg.norm(Rcent[pairs[:,0]] - Rcent[pairs[:,1]], axis=1)

    b = (bAng - bAng.min()) / (np.ptp(bAng) + 1e-12)
    dn= (d    - d.min())    / (np.ptp(d)    + 1e-12)
    w = np.exp(-3.0*b - 2.0*dn)

    W = np.zeros((nR, nR), dtype=float)
    W[pairs[:,0], pairs[:,1]] = w
    W[pairs[:,1], pairs[:,0]] = w
    D = np.diag(W.sum(axis=1))
    L = D - W

    evals, evecs = np.linalg.eigh(L)
    if target_k is None:
        m = min(25, len(evals))
        gaps = np.diff(evals[:m])
        k = int(np.argmax(gaps) + 1) if gaps.size else 1
        k = max(2, min(k, min(12, nR)))
    else:
        k = int(max(2, min(target_k, nR)))

    X = evecs[:, :k]
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

    rng = np.random.RandomState(0)
    C = X[rng.choice(nR, size=k, replace=False)]
    labels = np.zeros(nR, dtype=int)
    for _ in range(50):
        dist = ((X[:,None,:]-C[None,:,:])**2).sum(axis=2)
        new = np.argmin(dist, axis=1)
        if np.array_equal(new, labels): break
        labels = new
        for j in range(k):
            msk = labels==j
            if msk.any(): C[j] = X[msk].mean(axis=0)

    merged = []
    for lab in range(k):
        idx = np.nonzero(labels==lab)[0]
        if idx.size == 0: continue
        faces = np.concatenate([regions[i] for i in idx])
        merged.append(faces)
    return merged

def segment_organic(mesh: trimesh.Trimesh,
                    angle_thr_deg: Optional[float] = None,
                    min_faces_region: int = 200,
                    target_k: Optional[int] = None,
                    min_faces_part: int = 400) -> List[Part]:
    regs = _regions_by_dihedral(mesh, angle_thr_deg=angle_thr_deg, min_faces_region=min_faces_region)
    regs2 = _spectral_merge(mesh, regs, target_k=target_k)
    parts = []
    for i, faces in enumerate(regs2):
        if faces.size < min_faces_part:
            continue
        sub = _submesh_from_faces(mesh, faces)
        parts.append(Part(name=f"Object_{i+1}", mesh=sub, face_idx=faces))
    if not parts and regs2:
        sizes = [r.size for r in regs2]
        i = int(np.argmax(sizes))
        sub = _submesh_from_faces(mesh, regs2[i])
        parts = [Part(name="Object_1", mesh=sub, face_idx=regs2[i])]
    return parts

