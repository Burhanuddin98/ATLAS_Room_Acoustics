from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Optional
import itertools

_id_counter = itertools.count(1)

def new_id(prefix='N'):
    return f'{prefix}{next(_id_counter):06d}'

@dataclass
class MeshNode:
    name: str
    uid: str
    path: str
    geom: 'trimesh.Trimesh'          # forward ref; actual type at runtime
    material: str = '(none)'

class SceneModel:
    def __init__(self):
        self.nodes: List[MeshNode] = []          # list of submeshes (parts)

    def clear(self):
        self.nodes.clear()

    def add_nodes(self, nodes: List[MeshNode]):
        self.nodes.extend(nodes)

    def by_uid(self, uid: str) -> Optional[MeshNode]:
        for n in self.nodes:
            if n.uid == uid:
                return n
        return None
