from __future__ import annotations
import json, glob, os
from typing import Optional
from atlas.core.materials import Material, MaterialLibrary

def _clip01(x): 
    try: 
        return max(0.0, min(1.0, float(x)))
    except Exception:
        return 0.0

def load_first_library(search_dir: str = r'C:\ATLAS\materials',
                       fallback_pkg_path: str = None) -> MaterialLibrary:
    # Find the first *.json in the materials folder
    candidates = sorted(glob.glob(os.path.join(search_dir, '*.json')))
    data = None
    path = None
    if candidates:
        path = candidates[0]
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    elif fallback_pkg_path and os.path.exists(fallback_pkg_path):
        with open(fallback_pkg_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

    if data is None:
        # minimal built-in default with octave bands
        bands = [125,250,500,1000,2000,4000,8000]
        lib = MaterialLibrary(bands_hz=bands)
        lib.materials['Concrete'] = Material('Concrete', bands, [0.02]*7, [0.05]*7, 'reflective_low', 'Default')
        lib.materials['Carpet']   = Material('Carpet', bands, [0.02,0.06,0.14,0.37,0.60,0.65,0.70], [0.20]*7, 'porous', 'Default')
        return lib

    # Try to parse your 1/3-oct schema (name -> {kind, alpha[], scatter[]})
    meta = data.get('_meta', {})
    bands = meta.get('bands_hz') or data.get('bands_hz')
    if not bands or not isinstance(bands, list):
        raise ValueError('Material library missing bands_hz metadata.')

    mats = {}
    materials = data.get('materials') or {}
    for name, spec in materials.items():
        alpha   = [ _clip01(v) for v in spec.get('alpha', []) ]
        scatter = [ _clip01(v) for v in spec.get('scatter', [0.1]*len(alpha)) ]
        # Pad or trim to bands length
        if len(alpha)   < len(bands): alpha   = alpha + [alpha[-1]]*(len(bands)-len(alpha))
        if len(scatter) < len(bands): scatter = scatter + [scatter[-1]]*(len(bands)-len(scatter))
        alpha   = alpha[:len(bands)]
        scatter = scatter[:len(bands)]
        mats[name] = Material(
            name=name, bands_hz=bands,
            alpha=alpha, scatter=scatter,
            kind=spec.get('kind', 'generic'),
            notes=spec.get('notes', '')
        )
    return MaterialLibrary(bands_hz=bands, materials=mats)

def search_materials(lib: MaterialLibrary, query: str):
    q = (query or '').strip().lower()
    if not q: 
        return lib.names()
    return [n for n in lib.names() if q in n.lower()]
