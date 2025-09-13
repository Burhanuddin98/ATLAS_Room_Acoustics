from __future__ import annotations
import numpy as np, math, io, json, trimesh
from typing import Dict, List, Tuple

_BANDS = (125,250,500,1000,2000,4000)
def bands(): return _BANDS
def alpha_to_reflect(a: float|np.ndarray) -> float|np.ndarray:
    a = np.clip(np.asarray(a, dtype=float), 0.0, 0.99); return (1.0 - a)**0.5

def shoot_ir(parts: list[tuple[str,trimesh.Trimesh]],
             assign: dict[str,str],
             mat_db: dict[str,dict[str,float]],
             src: np.ndarray, rec: np.ndarray,
             fs: int=48000, t_max: float=2.0, n_rays: int=80000, max_bounces: int=8, c: float=343.0):
    N = int(fs*t_max)+1
    ir = np.zeros((len(_BANDS), N), float)
    if not parts: return ir, np.array(_BANDS)

    meshes=[]; Rs=[]; 
    for name, M in parts:
        m = M if isinstance(M, trimesh.Trimesh) else M.as_trimesh()
        m = m.copy(); m.remove_duplicate_faces(); _ = m.edges_unique
        meshes.append(m)
        mat = (assign.get(name) or assign.get(name.lower()) or "default").lower()
        Rb = np.array([mat_db.get(mat, mat_db.get("default", {})).get(str(int(b)), 0.2) for b in _BANDS], float)
        Rb = alpha_to_reflect(Rb)
        Rs.append(np.tile(Rb, (len(m.faces),1)))
    U = trimesh.util.concatenate(meshes)
    Rtab = np.vstack(Rs) if Rs else np.zeros((len(U.faces), len(_BANDS)))
    inter = (trimesh.ray.ray_pyembree.RayMeshIntersector(U) 
             if hasattr(trimesh.ray, "ray_pyembree") else U.ray)

    i = np.arange(n_rays, dtype=float)+0.5
    phi = 2.0*math.pi*i/((1.0+math.sqrt(5.0))/2.0)
    cz = 1.0 - 2.0*i/n_rays; sz = np.sqrt(np.maximum(0.0, 1.0 - cz*cz))
    dirs = np.stack([sz*np.cos(phi), sz*np.sin(phi), cz],1)
    eps=1e-5
    origins = np.repeat(src[None,:], n_rays, 0) + eps*dirs
    d = dirs.copy()
    e = np.ones((n_rays,len(_BANDS)), float)/n_rays
    alive = np.ones(n_rays, bool)

    for _ in range(max_bounces+1):
        if not alive.any(): break
        loc = inter.intersects_location(origins[alive], d[alive], multiple_hits=False)
        if isinstance(loc, tuple) and len(loc)==3:
            P,Fidx,Dist = loc
        else:
            P,Fidx,Dist = inter.intersects_location(origins[alive], d[alive])
        idx_alive = np.nonzero(alive)[0]
        if len(Dist)==0: break
        hit_idx = idx_alive[:len(Dist)]
        hitmask = np.zeros_like(alive); hitmask[hit_idx]=True

        v = rec[None,:] - origins[hitmask]
        td = (v*d[hitmask]).sum(1)
        near = (td>0.0) & (td<Dist-1e-4)
        if near.any():
            t_arr = td[near]/c; nidx = np.minimum((t_arr*fs).astype(int), N-1)
            spread = 1.0/np.maximum(1e-4, td[near]**2)
            ir[:, nidx] += (e[near]*spread[:,None]).T

        Rh = Rtab[Fidx]
        e = e[hitmask]*Rh
        keep = (e.sum(1) > 1e-8)
        if not keep.any(): break

        tri = U.triangles[Fidx[keep]]
        nrm = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
        nrm /= (np.linalg.norm(nrm, axis=1, keepdims=True)+1e-12)
        din = d[hitmask][keep]
        dref = din - 2.0*np.sum(din*nrm,1,keepdims=True)*nrm
        origins = P[keep] + eps*dref
        d = dref; alive = np.ones(len(origins), bool); e = e[keep]
    return ir, np.array(_BANDS)
