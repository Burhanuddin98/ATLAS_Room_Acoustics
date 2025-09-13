from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np
import trimesh
from atlas.core.scene import MeshNode

# Labels we will output
LABELS = ("Floor", "Ceiling", "Wall", "Glass", "Furniture", "Unknown")

# Default label -> material mapping (you can edit these names to match your library)
DEFAULT_CLASS_TO_MATERIAL = {
    "Floor":     "Carpet",
    "Ceiling":   "Gypsum",
    "Wall":      "Concrete",
    "Glass":     "Glass",
    "Furniture": "Wood",
    "Unknown":   "(none)",
}

def default_class_to_material() -> Dict[str, str]:
    return dict(DEFAULT_CLASS_TO_MATERIAL)

def _safe_area(mesh: trimesh.Trimesh) -> float:
    try:
        return float(mesh.area)
    except Exception:
        return 0.0

def _dominant_normal_axis(mesh: trimesh.Trimesh) -> Tuple[int, float]:
    """
    Returns the dominant normal axis (0=x,1=y,2=z) and its mean absolute component in [0,1].
    """
    try:
        n = np.asarray(mesh.face_normals, dtype=float)
        if n.size == 0:
            return 2, 0.0
        mean_abs = np.mean(np.abs(n), axis=0)  # (3,)
        axis = int(np.argmax(mean_abs))
        return axis, float(mean_abs[axis])
    except Exception:
        return 2, 0.0

def _verticality_score(mesh: trimesh.Trimesh) -> float:
    # how horizontal the normals are on average (=> vertical surfaces)
    try:
        n = np.asarray(mesh.face_normals, dtype=float)
        if n.size == 0:
            return 0.0
        return float(np.mean(np.sqrt(n[:,0]**2 + n[:,1]**2)))
    except Exception:
        return 0.0

def _flatness_ratio(mesh: trimesh.Trimesh) -> float:
    # bounding-box flatness: min extent / max extent (near 0 => very flat)
    try:
        ext = (mesh.bounds[1] - mesh.bounds[0]).astype(float)
        if ext.size != 3:
            return 1.0
        mx = float(np.max(ext) + 1e-12)
        mn = float(np.min(ext))
        return mn / mx
    except Exception:
        return 1.0

def _thickness_estimate(mesh: trimesh.Trimesh) -> float:
    # crude: smallest bbox extent
    try:
        ext = (mesh.bounds[1] - mesh.bounds[0]).astype(float)
        return float(np.min(ext))
    except Exception:
        return 0.0

def _center_z(mesh: trimesh.Trimesh) -> float:
    try:
        c = mesh.bounds.mean(axis=0)
        return float(c[2])
    except Exception:
        return 0.0

def _extents(mesh: trimesh.Trimesh) -> np.ndarray:
    try:
        return (mesh.bounds[1] - mesh.bounds[0]).astype(float)
    except Exception:
        return np.zeros(3, dtype=float)

def classify_parts(nodes: List[MeshNode]) -> Dict[str, Tuple[str, float]]:
    """
    Returns {uid: (label, confidence)} for each MeshNode in nodes.
    Heuristics:
      - Floor: flat, horizontal, close to scene min Z
      - Ceiling: flat, horizontal, close to scene max Z
      - Wall: tall, vertical normals, large area
      - Glass: very thin thickness (smallest bbox extent), large, and near-vertical
      - Furniture: small-ish area/volume vs scene
      - Unknown: fallback
    """
    if not nodes:
        return {}

    # Scene Z-range for contextual thresholds
    zmins, zmaxs = [], []
    for n in nodes:
        try:
            zmins.append(float(n.geom.bounds[0,2]))
            zmaxs.append(float(n.geom.bounds[1,2]))
        except Exception:
            pass
    scene_zmin = min(zmins) if zmins else 0.0
    scene_zmax = max(zmaxs) if zmaxs else 0.0
    scene_height = max(scene_zmax - scene_zmin, 1e-6)

    # Reference areas to scale "big enough"
    areas = [max(_safe_area(n.geom), 1e-6) for n in nodes]
    area_med = float(np.median(areas)) if areas else 1.0
    area_max = float(max(areas)) if areas else 1.0

    result: Dict[str, Tuple[str, float]] = {}
    for n in nodes:
        m = n.geom
        area = _safe_area(m)
        ext = _extents(m)
        centerZ = _center_z(m)
        dom_axis, dom_strength = _dominant_normal_axis(m)
        verticality = _verticality_score(m)  # 1 ~ mostly vertical faces
        flatness = _flatness_ratio(m)        # 0 ~ very flat
        thick = _thickness_estimate(m)
        rel_area = area / (area_max + 1e-9)

        # thresholds (tweakable)
        near_floor = (centerZ - scene_zmin) <= 0.10 * scene_height
        near_ceiling = (scene_zmax - centerZ) <= 0.10 * scene_height
        is_flat = flatness <= 0.10
        is_thin = thick <= 0.03 * max(ext.max(), 1e-6)  # thin sheet
        mostly_horizontal_normals = (dom_axis == 2 and dom_strength >= 0.65)
        mostly_vertical_normals = (verticality >= 0.65)

        label = "Unknown"
        conf = 0.30

        # Floor
        if is_flat and mostly_horizontal_normals and near_floor:
            label = "Floor"; conf = 0.85
        # Ceiling
        elif is_flat and mostly_horizontal_normals and near_ceiling:
            label = "Ceiling"; conf = 0.85
        # Walls
        elif mostly_vertical_normals and rel_area >= 0.25:
            label = "Wall"; conf = 0.75
        # Glass (thin, vertical-ish, not tiny)
        elif is_thin and mostly_vertical_normals and rel_area >= 0.10:
            label = "Glass"; conf = 0.65
        # Furniture (smaller area and not flat like slab)
        elif rel_area <= 0.15 and not is_flat:
            label = "Furniture"; conf = 0.60

        result[n.uid] = (label, conf)

    return result
