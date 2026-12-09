from collections import defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Self, override

import numpy as np
from pydantic import BaseModel, FilePath, NewPath, validate_call

from graphatoms.dataclasses._numpydantic import NDArray
from graphatoms.system import SysGraph  # type: ignore
from graphatoms.utils.bytestool import atomic_write


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity between row vectors of `a` and `b`."""
    a_norm = np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = np.linalg.norm(b, axis=1, keepdims=True)
    a_unit = np.divide(
        a, a_norm, out=np.zeros_like(a, dtype=float), where=a_norm > 0
    )
    b_unit = np.divide(
        b, b_norm, out=np.zeros_like(b, dtype=float), where=b_norm > 0
    )
    return a_unit @ b_unit.T


class Scheduler(BaseModel):
    dR: dict[str, NDArray] = {}
    is_fixed: dict[str, NDArray] = {}
    # Batch-frozen Known-SP vectors for in-flight IP-SPS (Hayakawa et al. 2021)
    sp_hashes: dict[str, list[str]] = {}
    sp_dR: dict[str, NDArray] = {}
    sp_modes: dict[str, NDArray] = {}
    # Cached L0 Hessian soft modes per cluster (shape: (K, 3 * n_free))
    soft_modes: dict[str, NDArray] = {}

    @override
    def __str__(self) -> str:
        msg = " ".join(f"{k}:{len(v)}dR" for k, v in self.dR.items())
        sp_msg = " ".join(f"{k}:{len(v)}SP" for k, v in self.sp_hashes.items())
        parts = [p for p in (msg, sp_msg) if p]
        return f"{self.__class__.__name__}({' | '.join(parts)})"

    def clear(self) -> None:
        self.is_fixed.clear()
        self.dR.clear()
        self.sp_hashes.clear()
        self.sp_dR.clear()
        self.sp_modes.clear()
        self.soft_modes.clear()

    def set_soft_modes(
        self,
        cluster_key: str,
        modes: np.ndarray | None,
    ) -> bool:
        """Cache normalized L0 Hessian soft modes for ``cluster_key``."""
        if modes is None:
            return False
        arr = np.asarray(modes, dtype=float)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            return False
        self.soft_modes[cluster_key] = arr.copy()
        return True

    def get_soft_modes(self, cluster_key: str) -> np.ndarray | None:
        """Return cached L0 soft modes for ``cluster_key``, or ``None``."""
        arr = self.soft_modes.get(cluster_key)
        return None if arr is None else arr.copy()

    def export_all_soft_modes(self) -> dict[str, np.ndarray]:
        """Return a snapshot dict of cached L0 soft modes for all clusters."""
        return {ck: arr.copy() for ck, arr in self.soft_modes.items()}

    def add_known_sp(
        self,
        cluster_key: str,
        event_hash: str,
        disp_flat: np.ndarray,
        mode_flat: np.ndarray | None = None,
    ) -> bool:
        """Record a confirmed saddle-point displacement & mode vector."""
        disp = np.asarray(disp_flat, dtype=float).reshape(-1)
        norm = float(np.linalg.norm(disp))
        if norm <= 1e-12:
            return False
        disp_unit = (disp / norm).reshape(1, -1)

        if mode_flat is not None:
            mode = np.asarray(mode_flat, dtype=float).reshape(-1)
            m_norm = float(np.linalg.norm(mode))
            mode_unit = (
                (mode / m_norm).reshape(1, -1)
                if m_norm > 1e-12
                else np.zeros_like(disp_unit)
            )
        else:
            mode_unit = np.zeros_like(disp_unit)

        hashes = self.sp_hashes.setdefault(cluster_key, [])
        if event_hash in hashes:
            return False
        if cluster_key in self.sp_dR:
            if self.sp_dR[cluster_key].shape[1] != disp_unit.shape[1]:
                return False
            self.sp_dR[cluster_key] = np.vstack(
                (self.sp_dR[cluster_key], disp_unit)
            )
            self.sp_modes[cluster_key] = np.vstack(
                (self.sp_modes[cluster_key], mode_unit)
            )
        else:
            self.sp_dR[cluster_key] = disp_unit
            self.sp_modes[cluster_key] = mode_unit
        hashes.append(event_hash)
        return True

    def get_known_sps(
        self,
        cluster_key: str,
    ) -> tuple[list[str], np.ndarray, np.ndarray | None] | None:
        """Return ``(hashes, unit_dR, unit_modes)`` for ``cluster_key``."""
        hashes = self.sp_hashes.get(cluster_key)
        if not hashes or cluster_key not in self.sp_dR:
            return None
        modes = self.sp_modes.get(cluster_key)
        return (
            list(hashes),
            self.sp_dR[cluster_key].copy(),
            (modes.copy() if modes is not None else None),
        )

    def export_all_known_sps(
        self,
    ) -> dict[str, tuple[list[str], np.ndarray, np.ndarray | None]]:
        """Return a snapshot dict of known SP vectors for all clusters."""
        out: dict[str, tuple[list[str], np.ndarray, np.ndarray | None]] = {}
        for ck in list(self.sp_hashes):
            entry = self.get_known_sps(ck)
            if entry is not None:
                out[ck] = entry
        return out

    @validate_call
    def write_npz(
        self,
        filename: FilePath | NewPath,
        *,
        compress: bool = True,
        **kwargs,
    ) -> FilePath:
        save: Callable = np.savez_compressed if compress else np.savez
        dct: dict[str, np.ndarray] = {}
        for k, v in self.is_fixed.items():
            dct[f"{k}_is_fixed"] = v
        for k, v in self.dR.items():
            dct[f"{k}_dR"] = v
        for k, hashes in self.sp_hashes.items():
            dct[f"{k}_sp_hashes"] = np.asarray(hashes, dtype=str)
        for k, v in self.sp_dR.items():
            dct[f"{k}_sp_dR"] = v
        for k, v in self.sp_modes.items():
            dct[f"{k}_sp_modes"] = v
        for k, v in self.soft_modes.items():
            dct[f"{k}_soft_modes"] = v
        atomic_write(
            target=filename,
            writer=lambda p: save(p, allow_pickle=False, **dct),
        )
        return filename

    @classmethod
    @validate_call
    def read_npz(cls, filename: FilePath, *args, **kwargs) -> Self:
        data: dict[str, dict[str, Any]] = defaultdict(dict)
        # Match longer suffixes first so "<key>_sp_dR" is not parsed as "_dR".
        suffixes = (
            "soft_modes",
            "sp_hashes",
            "sp_modes",
            "sp_dR",
            "is_fixed",
            "dR",
        )
        with np.load(filename) as npz:
            dct: Mapping[str, NDArray] = npz
            for k, v in dct.items():
                for field in suffixes:
                    if k.endswith(f"_{field}"):
                        key = k.removesuffix(f"_{field}")
                        if field == "sp_hashes":
                            data[field][key] = [str(x) for x in v.tolist()]
                        else:
                            data[field][key] = v
                        break
                else:
                    raise KeyError(f"Unknown scheduler entry: {k}")
        return cls(**data)

    def can_be_skip(
        self,
        graph: SysGraph | str,
        diffpositions: np.ndarray,
        *,
        is_fixed: np.ndarray | None = None,
        thetacutoff: float = 30.0,
        **kwargs,
    ) -> tuple[bool, float]:
        diffpositions = np.asarray(diffpositions, dtype=float)
        assert 0 <= thetacutoff <= 180, "thetacutoff must be in 0-180"
        if isinstance(graph, str):
            if is_fixed is None:
                is_fixed = np.zeros_like(diffpositions, dtype=bool).flatten()
            else:
                is_fixed = np.asarray(is_fixed, dtype=bool)
                if is_fixed.ndim == 1:
                    lst = [is_fixed, is_fixed, is_fixed]
                    is_fixed = np.column_stack(lst).flatten()
                elif is_fixed.ndim == 2:
                    assert is_fixed.shape == diffpositions.shape
                    is_fixed = is_fixed.flatten()
                else:
                    raise ValueError(
                        "is_fixed must be 1D or 2D, "
                        + f"but we got {is_fixed.shape}"
                    )
            key = str(graph)
        elif isinstance(graph, SysGraph):
            key = graph.get_key_for_metadata()
            if graph.is_fix is None:
                is_fixed = np.zeros_like(diffpositions, dtype=bool).flatten()
            else:
                lst = [graph.is_fix, graph.is_fix, graph.is_fix]
                is_fixed = np.column_stack(lst).flatten()
        else:
            raise ValueError(
                "graph must be str or SysGraph, "
                + f"but we got type={type(graph)}"
            )
        dR_new = diffpositions.flatten()[~is_fixed].reshape(1, -1)

        if key not in self.dR:
            self.dR[key] = dR_new
            self.is_fixed[key] = is_fixed
            # cosine similarity is -1.0 if
            # the angle is 180 degrees
            return (False, -1.0)
        else:
            assert np.all(is_fixed == self.is_fixed[key]), (
                f"is_fixed must be the same for the same graph({key})."
            )
            dR: NDArray = self.dR[key]
            assert dR.ndim == 2 and dR.shape[1] == dR_new.shape[1]
            cos: np.ndarray = _cosine_similarity(dR, dR_new)
            if np.max(cos) <= np.cos(np.deg2rad(thetacutoff)):
                self.dR[key] = np.vstack((dR, dR_new))  # row_stack
                return False, np.max(cos)
            return True, np.max(cos)


if __name__ == "__main__":
    import numpy as np
    from matplotlib import pyplot as plt

    arr = np.array([[1, 2], [3, 4], [5, 6]])
    print(arr)
    print(arr.reshape(1, -1))
    print(arr.flatten())
    print(arr.reshape(1, -1).flatten())
    print(arr.flatten().reshape(1, -1))

    obj = Scheduler()

    plt.figure(figsize=(5, 5))
    for i in range(20):
        print("-----------------")
        point = np.random.rand(2) - np.array([0.5, 0.5])
        skip, cos = obj.can_be_skip(
            "aaa",
            diffpositions=point,
            thetacutoff=15.0,
        )
        print(skip, cos, point)
        if not skip:
            plt.plot(
                [0, point[0]],
                [0, point[1]],
                c="blue",
            )
        plt.scatter(
            [point[0]],
            [point[1]],
            c="red" if skip else "blue",
            label="skip" if skip else "keep",
        )
    plt.xlim(-0.6, 0.6)
    plt.ylim(-0.6, 0.6)
    plt.title("Blue: Keep; Red: Skip")

    p = Path(__file__).with_suffix(".png")
    atomic_write(
        p,
        writer=lambda p: plt.savefig(p),
    )
    obj.write_npz(p.with_suffix(".npz"))
