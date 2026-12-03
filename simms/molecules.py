# SPDX-License-Identifier: MIT
"""Reusable element-labelled molecular graphs for weighted common-edge matching."""
from dataclasses import dataclass

import numpy as np
from matchms import SpectraCollection
from rdkit import Chem


@dataclass(frozen=True, eq=False)
class _Graph:
    key: str
    elements: np.ndarray
    adjacency: np.ndarray
    # Per vertex: element, weighted degree, signature order, neighbor offset, count.
    vertices: np.ndarray
    # Per incident edge: neighbor index, neighbor element, doubled bond order.
    neighbors: np.ndarray
    weight: int
    weight_gcd: int


def _readonly(array):
    array.flags.writeable = False
    return array


def _graph(mol, key):
    atoms = list(mol.GetAtoms())
    # Keep the search frontier connected within each component. Break ties by
    # ring membership and degree, then by input index for deterministic searches.
    remaining = set(range(len(atoms)))
    adjacent = [set(n.GetIdx() for n in atom.GetNeighbors()) for atom in atoms]
    order, visited = [], set()
    while remaining:
        i = max(remaining, key=lambda a: (len(adjacent[a] & visited), atoms[a].IsInRing(),
                                          len(adjacent[a]), -a))
        order.append(i)
        visited.add(i)
        remaining.remove(i)
    index = {old: new for new, old in enumerate(order)}
    elements = np.array([atoms[i].GetAtomicNum() for i in order], dtype=np.uint8)
    adj = np.zeros((len(order), len(order)), dtype=np.uint8)
    for bond in mol.GetBonds():
        scaled = 2 * bond.GetBondTypeAsDouble()
        if scaled != int(scaled) or not 0 <= scaled <= 255:
            raise ValueError("Bond order cannot be represented in half units")
        a, b = index[bond.GetBeginAtomIdx()], index[bond.GetEndAtomIdx()]
        adj[a, b] = adj[b, a] = int(scaled)
    degree = adj.sum(axis=1, dtype=np.int32)
    by_type = np.lexsort((-degree, elements))
    neighbors, vertices = [], []
    for i in range(len(order)):
        edges = sorted(((int(j), int(elements[j]), int(adj[i, j])) for j in np.flatnonzero(adj[i])),
                       key=lambda edge: (edge[1], -edge[2], edge[0]))
        vertices.append((elements[i], degree[i], by_type[i], len(neighbors), len(edges)))
        neighbors.extend(edges)
    return _Graph(key, _readonly(elements), _readonly(adj),
                  _readonly(np.array(vertices, np.int32).reshape(-1, 5)),
                  _readonly(np.array(neighbors, np.int32).reshape(-1, 3)),
                  int(degree.sum() // 2), int(np.gcd.reduce(adj.ravel(), initial=0)))


@dataclass(frozen=True, eq=False)
class MolecularGraphs:
    """Unique molecular graphs and a read-only index back to input order.

    An index of -1 represents a missing or unparseable structure. Bond orders
    in each graph's adjacency matrix are doubled integers. Metadata sources
    are tried in SMILES, then InChI order.
    """

    graphs: tuple
    index: np.ndarray

    def __post_init__(self):
        graphs = tuple(self.graphs)
        if not all(isinstance(g, _Graph) for g in graphs):
            raise TypeError("graphs must contain prepared molecular graphs")
        ids = np.asarray(self.index)
        if ids.ndim != 1 or ids.dtype.kind not in "iu":
            raise ValueError("index must be a one-dimensional integer array")
        if ids.size and (ids.min() < -1 or ids.max() >= len(graphs)):
            raise ValueError("molecular graph index out of range")
        object.__setattr__(self, "graphs", graphs)
        object.__setattr__(self, "index", _readonly(ids.astype(np.int32)))

    def __len__(self):
        return len(self.index)

    @classmethod
    def from_smiles(cls, smiles_list):
        """Prepare a sequence or iterable of SMILES strings."""
        return cls._prepare(smiles_list, "smiles")

    @classmethod
    def from_mols(cls, mol_list):
        """Prepare RDKit molecules without mutating caller-owned atoms."""
        return cls._prepare(mol_list, "mol")

    @classmethod
    def from_spectra(cls, spectra):
        """Read spectrum metadata, or accept already prepared graphs."""
        return cls._prepare(spectra, "auto")

    @classmethod
    def _prepare(cls, items, kind):
        if isinstance(items, cls):
            return items
        if isinstance(items, SpectraCollection):
            metadata = items.metadata
            items = (dict(zip(("smiles", "inchi"), row)) for row in
                     metadata.reindex(columns=["smiles", "inchi"]).itertuples(index=False, name=None))
        graphs, indices = [], []
        keys, parsed = {}, {}

        def register(mol):
            if mol is None or not mol.GetNumAtoms():
                return -1
            try:
                key = Chem.MolToSmiles(mol, allBondsExplicit=True)
                if key not in keys:
                    graph = _graph(mol, key)
                    keys[key] = len(graphs)
                    graphs.append(graph)
                return keys[key]
            except (RuntimeError, ValueError, OverflowError):
                return -1

        def parse(value, inchi=False):
            if not isinstance(value, str) or not value.strip():
                return -1
            token = value.strip()
            key = (inchi, token)
            if key not in parsed:
                try:
                    mol = Chem.MolFromInchi(token) if inchi else Chem.MolFromSmiles(token)
                    parsed[key] = register(mol)
                except (RuntimeError, ValueError):
                    parsed[key] = -1
            return parsed[key]

        for item in items:
            idx = -1
            if kind != "smiles" and isinstance(item, Chem.Mol):
                idx = register(item)
            elif kind != "mol" and isinstance(item, str):
                idx = parse(item)
            elif kind == "auto" and hasattr(item, "get"):
                idx = parse(item.get("smiles"))
                if idx < 0:
                    idx = parse(item.get("inchi"), inchi=True)
            indices.append(idx)
        return cls(tuple(graphs), np.array(indices, dtype=np.int32))
