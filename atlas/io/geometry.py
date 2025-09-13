from __future__ import annotations
from typing import List, Tuple
import os
import numpy as np
import trimesh

from atlas.core.scene import MeshNode, new_id
from atlas.analysis.segment_adaptive import segment_welded_room
from atlas.analysis.segment_organic import segment_organic

# -------- cleanup --------
def _clean(m: trimesh.Trimesh) -> trimesh.Trimesh:
    for fn in ("remove_degenerate_faces","remove_duplicate_faces","remove_infinite_values","fill_holes"):
        f = getattr(m, fn, None)
        if callable(f):
            try:
                f()
            except Exception:
                pass
    _ = m.edges_unique
    return m

# -------- public utils used by UI --------
def scaled_copy(mesh: trimesh.Trimesh, scale: float) -> trimesh.Trimesh:
    m = mesh.copy()
    s = float(scale)
    if abs(s - 1.0) > 1e-12:
        m.apply_scale(s)
    _ = m.edges_unique
    return m

def geometry_stats(mesh: trimesh.Trimesh) -> dict:
    wat = bool(mesh.is_watertight)
    vol = float(mesh.volume) if wat else None
    return {
        "faces": int(len(mesh.faces)),
        "verts": int(len(mesh.vertices)),
        "bounds": mesh.bounds.tolist(),
        "extents": (mesh.bounds[1] - mesh.bounds[0]).tolist(),
        "area": float(mesh.area),
        "volume": vol,
        "watertight": wat,
        "name": mesh.metadata.get("name") or "",
    }

# -------- environment box helpers --------
def _extents_from_bounds(bounds: np.ndarray) -> np.ndarray:
    return (bounds[1] - bounds[0]).astype(np.float64)

def compute_aabb(mesh: trimesh.Trimesh):
    bounds = mesh.bounds
    center = bounds.mean(axis=0)
    ext = _extents_from_bounds(bounds)
    return center, ext, np.eye(4)

def compute_obb(mesh: trimesh.Trimesh):
    try:
        obb = mesh.bounding_box_oriented
        T = np.array(obb.primitive.transform, dtype=np.float64)
        ext = np.array(obb.primitive.extents, dtype=np.float64)
        center = T[:3, 3]
        return center, ext, T
    except Exception:
        c, e, T = compute_aabb(mesh)
        return c, e, T

def expand_extents(extents: np.ndarray, margin: float) -> np.ndarray:
    margin = max(float(margin), 0.0)
    return extents * (1.0 + margin)

def make_box_trimesh(center: np.ndarray, extents: np.ndarray, transform: np.ndarray | None = None) -> trimesh.Trimesh:
    box = trimesh.creation.box(extents=extents)
    T = np.eye(4)
    if transform is not None:
        T[:] = transform
        # ensure rotation part is orthonormal
        U, _, Vt = np.linalg.svd(T[:3,:3]); T[:3,:3] = U @ Vt
    T[:3, 3] = np.asarray(center, dtype=np.float64)
    box.apply_transform(T)
    return box

def build_environment_box(mesh: trimesh.Trimesh, mode: str = "obb", margin: float = 0.05) -> trimesh.Trimesh:
    mode = (mode or "obb").lower()
    if mode == "obb":
        center, ext, T = compute_obb(mesh)
        ext = expand_extents(ext, margin)
        # clean rotation
        U, _, Vt = np.linalg.svd(T[:3,:3]); R = U @ Vt
        T_clean = np.eye(4); T_clean[:3,:3] = R; T_clean[:3,3] = center
        return make_box_trimesh(center=center, extents=ext, transform=T_clean)
    else:
        center, ext, _ = compute_aabb(mesh)
        ext = expand_extents(ext, margin)
        return make_box_trimesh(center=center, extents=ext, transform=None)

def unit_environment_box() -> trimesh.Trimesh:
    return trimesh.creation.box(extents=(1.0, 1.0, 1.0))

def env_extents_from_mesh(box_mesh: trimesh.Trimesh):
    ext = (box_mesh.bounds[1] - box_mesh.bounds[0]).astype(float)
    return tuple(float(e) for e in ext)

def env_surface_volume(extents: Tuple[float,float,float]):
    Lx, Ly, Lz = extents
    surf = 2.0*(Lx*Ly + Lx*Lz + Ly*Lz)
    vol  = Lx*Ly*Lz
    return surf, vol

def env_floor_ceiling_walls(extents: Tuple[float,float,float]):
    Lx, Ly, Lz = extents
    floor = Lx*Ly
    ceil  = floor
    walls = 2.0*(Lx*Lz + Ly*Lz)
    return floor, ceil, walls

# -------- loader with segmentation selector --------
def load_scene(path: str) -> list[MeshNode]:
    """
    Load mesh/scene and return a list of MeshNode parts.

    Env vars:
      ATLAS_SEGMENT_MODE   = "organic" | "room6" (default: room6 path)
      ATLAS_FORCE_ROOM6    = 1/true/yes to force 6-plane split in room6 mode
      ATLAS_ORG_ANGLE      = float degrees (optional; organic mode)
      ATLAS_ORG_TARGETK    = int target clusters (optional; organic mode)
    """
    obj = trimesh.load(path, force="scene")
    nodes: List[MeshNode] = []

    # 1) Keep authored parts if multiple geometries exist
    if isinstance(obj, trimesh.Scene) and len(obj.geometry) > 1:
        for name, g in obj.geometry.items():
            m = g if isinstance(g, trimesh.Trimesh) else g.as_trimesh()
            if m is None or len(m.faces) == 0:
                continue
            m = _clean(m)
            uid = new_id("M")
            nodes.append(MeshNode(uid=uid, name=name or f"Part_{uid}", path=path, geom=m))
        if nodes:
            return nodes

    # 2) Single mesh path
    if isinstance(obj, trimesh.Scene):
        try:
            obj = obj.dump(concatenate=True)
        except Exception:
            if len(obj.geometry):
                obj = list(obj.geometry.values())[0].as_trimesh()

    if not isinstance(obj, trimesh.Trimesh):
        obj = obj.as_trimesh()

    mesh = _clean(obj)

    # Mode selector
    mode = os.environ.get("ATLAS_SEGMENT_MODE", "").lower()
    if mode == "organic":
        ang = os.environ.get("ATLAS_ORG_ANGLE", "").strip()
        tK  = os.environ.get("ATLAS_ORG_TARGETK", "").strip()
        angle_thr = float(ang) if ang else None
        target_k  = int(tK) if tK else None
        parts = segment_organic(
            mesh,
            angle_thr_deg=angle_thr,
            min_faces_region=200,
            target_k=target_k,
            min_faces_part=400,
        )
    else:
        force_flag = os.environ.get("ATLAS_FORCE_ROOM6", "0").lower() not in ("", "0", "false", "no")
        parts = segment_welded_room(mesh, force_room6=force_flag, log=None)

    for p in parts:
        uid = new_id("M")
        nodes.append(MeshNode(uid=uid, name=p.name or f"Part_{uid}", path=path, geom=p.mesh))

    return nodes
