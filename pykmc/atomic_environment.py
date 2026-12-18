"""Defines the `AtomicEnvironment` class for characterizing and computing local atomic environments."""

from __future__ import annotations

import numpy as np
from .environments import cna, coordination, graph, identify_diamond
from .config import RegionConfig
from .region import Region


class AtomicEnvironment:
    """Computes and stores atomic environment ID based on a specified style.

    Attributes
    ----------
    style : str
        The atomic environment style (e.g., 'cna', 'graph', 'cna/graph').
    neighbors_list : list[list[int]]
        first neighbors lists
    environment_list : list[list[int]] or None
        Optional. lists of atoms in environments (used for 'graph' or 'cna/graph' styles).
    neighbors_add : int or None
        Optional. When `style` is 'cna/graph', specifies the N-th shell of neighbors whose graph IDs should also be computed.
    atomic_environment_list : list
        Computed atomic environment ID for each atom. **Populated during initialization**
        based on the chosen `style`.

    Raises
    ------
    Exception
        If the specified 'AtomicEnvironment' style in `config` is unknown.

    """

    def __init__(
        self,
        style: str,
        neighbors_list: list[list[int]] | None = None,
        environment_list: list[list[int]] | None = None,
        neighbors_add: int = 0,
        types: list[str] | None = None,
        coloring_mode: str = "full",
        region: RegionConfig | None = None,
        positions: np.ndarray | None = None,
        atom_types: list[str] | None = None,
        coordination_threshold: int | None = None,
    ) -> None:
        self.style = style
        self.neighbors_list = neighbors_list
        self.environment_list = environment_list
        self.neighbors_add = neighbors_add
        self.coordination_threshold = coordination_threshold
        self.types = types
        self.coloring_mode = coloring_mode
        # Atom indices labelled noncrystal, from before `neighbors_add`.
        self.noncrystal_ids: list[int] = []

        # Compute the atomic environment ID and store it in self.atomic_environment_list
        match self.style:
            case "cna":
                self.atomic_environment_list = self.compute_cna()
            case "graph":
                self.atomic_environment_list = self.compute_graph(
                    neighbors_list, environment_list
                )
            case "cna/graph":
                self.atomic_environment_list = self.compute_cnagraph(
                    neighbors_list, environment_list
                )
            case "coordination":
                self.atomic_environment_list = self.compute_coordination()
            case "coordination/graph":
                self.atomic_environment_list = self.compute_coordinationgraph(
                    neighbors_list, environment_list
                )
            case "diamond/graph":
                self.atomic_environment_list = self.compute_diamondgraph(
                    neighbors_list, environment_list
                )
            case "region":
                self.atomic_environment_list = self.compute_region(
                    region, positions, atom_types
                )
            case _:
                raise Exception("Atomic environment style unknown")

    def get_atoms_with_id(self, id: str) -> list[int]:
        """Return list of atom indices whose environment matches the given ID.

        Parameters
        ----------
        id : str
            The match ID.

        Returns
        -------
        list[int]
            List of atom indices
        """
        return [i for i, e in enumerate(self.atomic_environment_list) if e == id]

    def get_new_environments(self, visited_environments: set[str]) -> list[str]:
        """
        Return the environment IDs that are not visited yet.

        The list is sorted: iterating over a set of str depends on PYTHONHASHSEED,
        which would make the order of event searches (and the random draws that
        follow) change from one run to the next even with a fixed seed.
        """
        # return list([]) #Set if you want to only test refinements
        return sorted(
            set(self.atomic_environment_list).difference(visited_environments)
        )

    def compute_region(
        self,
        r: RegionConfig | None,
        positions: np.ndarray | None,
        atom_types: list[str] | None,
    ) -> list[str]:
        """Classify each atom as ``'in'`` or ``'out'`` of the region.

        See :py:class:`pykmc.region.Region` for the selection rules.
        ``side='outside'`` inverts sphere, shell and box shapes. For a plane,
        ``side`` ('above'/'below') is read by the shape itself.
        """
        region = Region.create(
            r.region_type,
            config=r,
            types=r.types,
            indices=r.indices,
            invert=r.side == "outside",
        )
        inside = set(region.compute(positions, atom_types).select("inside"))
        return ["in" if i in inside else "out" for i in range(len(positions))]

    def _expand_non_crystal_idx(
        self, non_crystal_idx: list[int], neighbors_list: list[list[int]]
    ) -> list[int]:
        """Extend `non_crystal_idx` to its `self.neighbors_add`-th neighbour shell."""
        for _i in range(self.neighbors_add):  # Do it recursively
            tmp = []
            for idx in non_crystal_idx:
                tmp += neighbors_list[idx]
            non_crystal_idx = list(set(non_crystal_idx + tmp))
        return non_crystal_idx

    def _remember_noncrystal(
        self,
        labels: list[str],
        neighbors_list: list[list[int]],
        expand: bool = True,
    ) -> list[int]:
        """Return noncrystal indices, remembering the set from before `neighbors_add`.

        Parameters
        ----------
        labels : list[str]
            Classifier label of each atom, before any neighbour-shell expansion.
        neighbors_list : list[list[int]]
            First-neighbour lists used when `neighbors_add` expands the set.
        expand : bool
            False for a classifier that computes no graph id: the set is only
            remembered, and `neighbors_add` is not applied.

        Returns
        -------
        list[int]
            Indices whose graph id is computed. `self.noncrystal_ids` stays the
            indices labelled ``noncrystal`` before that expansion.

        """
        labelled = [i for i, label in enumerate(labels) if label == "noncrystal"]
        self.noncrystal_ids = list(labelled)
        if expand and self.neighbors_add:
            return self._expand_non_crystal_idx(labelled, neighbors_list)
        return labelled

    def compute_cna(self) -> list[str]:
        """See :py:func:`.environments.cna` for details on CNA computation."""
        labels = cna(self.neighbors_list)
        self._remember_noncrystal(labels, self.neighbors_list, expand=False)
        return labels

    def compute_graph(
        self, neighbors_list: list[list[int]], environment_list: list[list[int]]
    ) -> list[str]:
        """See :py:func:`.environment.graph` for detail on Graph Topology computation."""
        return graph(
            neighbors_list,
            environment_list,
            types=self.types if self.coloring_mode == "full" else None,
        )

    def compute_cnagraph(
        self, neighbors_list: list[list[int]], environment_list: list[list[int]]
    ) -> list[str]:
        """Compute CNA and then Graph Topology for all atoms that have a non cristalline environment.

        Parameters
        ----------
        neighbors_list : list[list[int]]
            first neighbors lists
        environment_list : list[list[int]]
            Optional. lists of atoms in environments (used for 'graph' or 'cna/graph' styles).

        Returns
        -------
        list[str]
            atomic environment ID for each atom

        """
        # Compute CNA ID. The remembered set is the noncrystal labels, before
        # neighbors_add expands who receives a graph id.
        list_hash = cna(neighbors_list)
        non_crystal_idx = self._remember_noncrystal(list_hash, neighbors_list)
        # Compute graph topo for all non cristalline atoms
        list_graphs_hash = graph(
            neighbors_list,
            environment_list,
            non_crystal_idx,
            types=self.types if self.coloring_mode == "full" else None,
        )
        for i, idx in enumerate(non_crystal_idx):
            list_hash[idx] = list_graphs_hash[i]

        return list_hash

    def compute_coordination(self) -> list[str]:
        """See :py:func:`.environments.coordination` for the coordination-number classifier."""
        # The config validator guarantees a threshold for coordination styles.
        assert self.coordination_threshold is not None, (
            "coordination_threshold must be set"
        )
        labels = coordination(self.neighbors_list, self.coordination_threshold)
        self._remember_noncrystal(labels, self.neighbors_list, expand=False)
        return labels

    def compute_coordinationgraph(
        self, neighbors_list: list[list[int]], environment_list: list[list[int]]
    ) -> list[str]:
        """Classify by coordination, then compute Graph Topology IDs for the non-crystal atoms.

        Parameters
        ----------
        neighbors_list : list[list[int]]
            first neighbors lists
        environment_list : list[list[int]]
            lists of atoms in environments (used for the graph computation)

        Returns
        -------
        list[str]
            atomic environment ID for each atom

        """
        # Coordination-number classification (validator guarantees a threshold for these styles)
        assert self.coordination_threshold is not None, (
            "coordination_threshold must be set"
        )
        list_hash = coordination(neighbors_list, self.coordination_threshold)
        non_crystal_idx = self._remember_noncrystal(list_hash, neighbors_list)

        # Compute graph topology only for the non-crystalline atoms
        list_graphs_hash = graph(
            neighbors_list,
            environment_list,
            non_crystal_idx,
            types=self.types if self.coloring_mode == "full" else None,
        )
        for i, idx in enumerate(non_crystal_idx):
            list_hash[idx] = list_graphs_hash[i]

        return list_hash

    def compute_diamondgraph(
        self, neighbors_list: list[list[int]], environment_list: list[list[int]]
    ) -> list[str]:
        """Return the environment IDs with diamond CNA, and graphs for non-crystal atoms."""
        # Compute identify diamant ID
        list_hash = identify_diamond(neighbors_list)
        non_crystal_idx = self._remember_noncrystal(list_hash, neighbors_list)
        # Compute graph topo for all non cristalline atoms
        list_graphs_hash = graph(
            neighbors_list,
            environment_list,
            non_crystal_idx,
            types=self.types if self.coloring_mode == "full" else None,
        )
        for i, idx in enumerate(non_crystal_idx):
            list_hash[idx] = list_graphs_hash[i]

        return list_hash


def frozen_atom_indices(
    region: RegionConfig | None,
    positions: np.ndarray,
    types: list[str] | np.ndarray | None,
) -> np.ndarray:
    """Return sorted indices selected by ``[frozen_atoms]``, or an empty array.

    Use full-system positions of shape (N, 3). Supply the corresponding
    atom types for a type-based selection. A missing region freezes no atoms.
    """
    if region is None:
        return np.array([], dtype=int)
    selected = AtomicEnvironment(
        style="region", region=region, positions=positions, atom_types=types
    ).get_atoms_with_id("in")
    return np.array(selected, dtype=int)
