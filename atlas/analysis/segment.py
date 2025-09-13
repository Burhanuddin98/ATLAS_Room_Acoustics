from __future__ import annotations
from typing import List
import numpy as np
import trimesh

# Optional: Open3D for plane segmentation & DBSCAN
try:
    import open3d as o3d
    _HAS_O3D = True
except Exception:
    _HAS_O3D = False

def _face_centroids(mesh: trimesh.Trimesh) -> np.ndarray:
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    return V[F].mean(axis=1)  # (nF,3)

def _diag_len(mesh: trimesh.Trimesh) -> float:
    b = np.asarray(mesh.bounds, dtype=np.float64)
    return float(np.linalg.norm(b[1] - b[0]))

def _submeshes_from_groups(mesh: trimesh.Trimesh, groups: List[List[int]]) -> List[trimesh.Trimesh]:
    if not groups:
        return []
    subs = mesh.submeshes(groups, only_watertight=False, append=True)
    out = []
    for m in subs:
        if not isinstance(m, trimesh.Trimesh):
            try:
                m = m.as_trimesh()
            except Exception:
                continue
        if len(m.faces) < 5:
            continue
        out.append(m)
    return out

def _plane_segments_o3d(mesh: trimesh.Trimesh, max_planes: int = 6) -> List[List[int]]:
    """Find large planes (floor, walls, ceiling) using O3D RANSAC on face centroids."""
    if not _HAS_O3D:
        return []
    C = _face_centroids(mesh)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(C))
    residual_idx = np.arange(len(C))
    groups: List[List[int]] = []

    diag = _diag_len(mesh)
    dist_thr = max(1e-5, 0.01 * diag)  # 1% of diag
    min_points = max(50, len(C)//100)  # sizeable planes only

    for _ in range(max_planes):
        if len(residual_idx) < min_points:
            break
        sub = pcd.select_by_index(residual_idx.tolist())
        try:
            plane, inliers = sub.segment_plane(distance_threshold=dist_thr, ransac_n=3, num_iterations=1000)
        except Exception:
            break
        inliers = np.asarray(inliers, dtype=np.int64)
        if inliers.size < min_points:
            break
        # Map back to original face indices
        sel = residual_idx[inliers].tolist()
        groups.append(sel)
        # Remove them and continue
        mask = np.ones(len(residual_idx), dtype=bool)
        mask[inliers] = False
        residual_idx = residual_idx[mask]
    return groups

def _dbscan_clusters_o3d(mesh: trimesh.Trimesh) -> List[List[int]]:
    """Cluster remaining faces by spatial proximity (face centroids) using O3D DBSCAN."""
    if not _HAS_O3D:
        return []
    C = _face_centroids(mesh)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(C))
    diag = _diag_len(mesh)
    eps = max(1e-5, 0.03 * diag)       # 3% of diag
    min_pts = max(20, len(C)//500)     # avoid tiny noise clusters
    try:
        labels = np.asarray(pcd.cluster_dbscan(eps=eps, min_points=int(min_pts), print_progress=False))
    except Exception:
        return []
    groups: List[List[int]] = []
    for lab in np.unique(labels):
        if lab < 0:
            continue
        idx = np.nonzero(labels == lab)[0]
        if idx.size >= 10:
            groups.append(idx.tolist())
    return groups

def _shatter_by_normal(mesh: trimesh.Trimesh, faces_idx: List[int]) -> List[List[int]]:
    """If a cluster mixes vertical & horizontal faces, split by normal orientation."""
    if not faces_idx:
        return []
    n = mesh.face_normals[faces_idx]
    hz = np.abs(n[:,2])
    vmask = hz < 0.5   # roughly vertical
    hmask = hz >= 0.5  # roughly horizontal
    out: List[List[int]] = []
    if vmask.sum() > 0:
        out.append([faces_idx[i] for i in np.nonzero(vmask)[0].tolist()])
    if hmask.sum() > 0:
        out.append([faces_idx[i] for i in np.nonzero(hmask)[0].tolist()])
    return out if len(out) > 1 else [faces_idx]

def segment_mesh_auto(mesh: trimesh.Trimesh) -> List[trimesh.Trimesh]:
    """
    Robust auto-segmentation:
      1) Extract big planes (RANSAC) -> groups
      2) DBSCAN cluster remaining faces -> groups
      3) Split mixed-orientation clusters by normals
      4) Build submeshes from all groups
      5) If still single, fall back to connected-components
    """
    nF = int(len(mesh.faces))
    if nF == 0:
        return []

    all_idx = set(range(nF))
    groups: List[List[int]] = []

    # 1) Planes (if Open3D present)
    plane_groups = _plane_segments_o3d(mesh)
    used = set(i for g in plane_groups for i in g)
    remain = list(sorted(all_idx - used))
    groups.extend(plane_groups)

    # 2) DBSCAN on remaining (if Open3D present)
    if remain and _HAS_O3D:
        # Build a temp mesh view to keep face indices aligned
        # We cluster using original centroids but select only 'remain' faces
        labels = np.full(nF, -1, dtype=int)
        # Run DBSCAN on remain faces only
        import open3d as o3d
        C = _face_centroids(mesh)
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(C[remain]))
        diag = _diag_len(mesh)
        eps = max(1e-5, 0.03 * diag)
        min_pts = max(10, nF//800)
        lab = np.asarray(pcd.cluster_dbscan(eps=eps, min_points=int(min_pts), print_progress=False))
        # Map back
        for loc, g in enumerate(lab):
            if g >= 0:
                labels[remain[loc]] = g
        for gval in np.unique(labels):
            if gval < 0:
                continue
            idx = np.nonzero(labels == gval)[0].tolist()
            if len(idx) >= 10:
                groups.append(idx)

    # 3) Split mixed clusters by orientation
    refined: List[List[int]] = []
    for g in groups:
        refined.extend(_shatter_by_normal(mesh, g))

    # Remove duplicates & trivial groups
    uniq = []
    seen = set()
    for g in refined:
        s = tuple(sorted(set(g)))
        if len(s) < 5:
            continue
        if s in seen:
            continue
        seen.add(s)
        uniq.append(list(s))

    # 4) Build submeshes
    subs = _submeshes_from_groups(mesh, uniq)

    # 5) Fallback if we ended up with nothing or a single submesh
    if len(subs) <= 1:
        for m in mesh.split(only_watertight=False):
            subs.append(m)
        # still none? return original
        if not subs:
            subs = [mesh]

    return subs
