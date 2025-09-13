from __future__ import annotations
import numpy as np
import trimesh

try:
    from trimesh.ray.ray_pyembree import RayMeshIntersector as Intersector
    _HAS_EMBREE = True
except Exception:
    from trimesh.ray.ray_triangle import RayMeshIntersector as Intersector
    _HAS_EMBREE = False

def shoot_rays(mesh: 'trimesh.Trimesh', origins: np.ndarray, directions: np.ndarray):
    \"\"\"Return dict with points, index_tri, distance for first hits.\"\"\"
    rmi = Intersector(mesh)
    try:
        points, idx_ray, idx_tri = rmi.intersects_location(origins, directions)
        dist = np.linalg.norm(points - origins[idx_ray], axis=1)
        return {\"points\": points, \"index_tri\": idx_tri, \"distance\": dist}
    except Exception:
        return {\"points\": np.empty((0,3)), \"index_tri\": np.empty((0,), dtype=int), \"distance\": np.empty((0,))}
