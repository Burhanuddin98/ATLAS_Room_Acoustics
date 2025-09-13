from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

@dataclass
class Material:
    name: str
    bands_hz: List[float]
    alpha: List[float]
    scatter: List[float]
    kind: str = 'generic'
    notes: str = ''

@dataclass
class MaterialLibrary:
    bands_hz: List[float]
    materials: Dict[str, Material] = field(default_factory=dict)

    def get(self, name: str) -> Optional[Material]:
        return self.materials.get(name)

    def names(self) -> List[str]:
        return sorted(self.materials.keys(), key=str.lower)

# Simple color dictionary (RGBA in 0..1)
_MAT_COLORS: Dict[str, Tuple[float,float,float,float]] = {
    'Concrete': (0.65, 0.65, 0.65, 0.45),
    'Carpet':   (0.50, 0.25, 0.20, 0.45),
    'Gypsum':   (1.00, 0.98, 0.85, 0.45),
    'Wood':     (0.72, 0.55, 0.30, 0.45),
    'Curtain':  (0.70, 0.10, 0.20, 0.45),
    'Glass':    (0.60, 0.80, 1.00, 0.30),
}

_DEFAULT_SOLID = (0.0, 1.0, 0.0, 0.30)   # neon-green translucent (fallback)

def color_for_material(name: str) -> tuple:
    if not name or name == '(none)':
        return _DEFAULT_SOLID
    # exact hit
    if name in _MAT_COLORS:
        return _MAT_COLORS[name]
    # fuzzy by keyword
    key = name.lower()
    if 'concrete' in key: return _MAT_COLORS['Concrete']
    if 'gypsum' in key or 'plaster' in key: return _MAT_COLORS['Gypsum']
    if 'carpet' in key: return _MAT_COLORS['Carpet']
    if 'wood' in key or 'plywood' in key: return _MAT_COLORS['Wood']
    if 'curtain' in key or 'fabric' in key: return _MAT_COLORS['Curtain']
    if 'glass' in key: return _MAT_COLORS['Glass']
    return _DEFAULT_SOLID

@dataclass
class MaterialAssignment:
    by_mesh_uid: Dict[str, str] = field(default_factory=dict)  # uid -> material name

    def set_for_mesh(self, mesh_uid: str, mat_name: str):
        self.by_mesh_uid[mesh_uid] = mat_name

    def get_for_mesh(self, mesh_uid: str) -> Optional[str]:
        return self.by_mesh_uid.get(mesh_uid)

    def clear_for_mesh(self, mesh_uid: str):
        self.by_mesh_uid.pop(mesh_uid, None)
