"""Psi4 で 1 分子を計算する. psi4 はこのファイルでだけ import する.

手順: RDKit で配座 → DFT 一点計算で配座を選ぶ → frequency の手法で最適化と振動数 → geometry の手法で最適化
      → 各計算レベルで一点計算
途中まで終わった結果は save() で保存し、中断後は続きから計算する。
"""
from __future__ import annotations

import time

import numpy as np

from hf_dft.conformers import single_molecule_confs

from .job import Settings, multiplicity

IMAG_TOL_CM = 20.0      # これより小さい虚振動は数値誤差とみなし、実振動として扱う
MAX_RETRY = 3           # 虚振動が残ったときに構造を崩してやり直す回数


class Engine:
    def __init__(self, settings: Settings, threads: int, memory_gb: float, log_path: str):
        import psi4
        self.psi4, self.s, self.log_path = psi4, settings, log_path
        psi4.core.set_output_file(log_path, True)
        psi4.set_num_threads(threads)
        psi4.set_memory(f"{int(memory_gb * 1000)} MB")

    def _reset(self, mult: int) -> None:
        self.psi4.core.clean()
        self.psi4.core.clean_options()
        self.psi4.set_options({"scf_type": "df", "geom_maxiter": 200, "maxiter": 200,
                               "reference": "uhf" if mult > 1 else "rhf"})

    def _molecule(self, symbols, coords, mult: int):
        xyz = "\n".join(f"{s} {x:.10f} {y:.10f} {z:.10f}" for s, (x, y, z) in zip(symbols, coords))
        # symmetry c1: 最適化の途中で対称性が変わると Psi4 が止まるため、対称性を使わない
        return self.psi4.geometry(f"0 {mult}\n{xyz}\nunits angstrom\nsymmetry c1\nno_reorient\nno_com")

    def _coords(self, mol) -> list[list[float]]:
        return (mol.geometry().np * self.psi4.constants.bohr2angstroms).tolist()

    def pick_conformer(self, smiles: str, mult: int):
        symbols, confs = single_molecule_confs(smiles, self.s.n_conformers, self.s.n_keep)
        if len(confs) == 1:
            return symbols, confs[0], 1
        energies = []
        for c in confs:
            self._reset(mult)
            energies.append(self.psi4.energy(self.s.geometry, molecule=self._molecule(symbols, c, mult)))
        return symbols, confs[int(np.argmin(energies))], len(confs)

    def minimum(self, symbols, coords, mult: int, log=print) -> dict:
        """虚振動のない構造と振動数を求める. 鞍点に落ちたら虚振動の向きに崩してやり直す."""
        for attempt in range(MAX_RETRY + 1):
            self._reset(mult)
            mol = self._molecule(symbols, coords, mult)
            self.psi4.optimize(self.s.frequency, molecule=mol)
            _, wfn = self.psi4.frequency(self.s.frequency, molecule=mol, return_wfn=True)
            va = wfn.frequency_analysis
            omega = np.array(va["omega"].data)
            vib = [i for i, k in enumerate(np.array(va["TRV"].data)) if k == "V"]
            imag = [i for i in vib if abs(omega[i].imag) > IMAG_TOL_CM]
            coords = self._coords(mol)
            if not imag or attempt == MAX_RETRY:
                break
            worst = max(imag, key=lambda i: abs(omega[i].imag))
            log(f"  虚振動 {abs(omega[worst].imag):.0f}i cm-1 → 構造を崩して再計算 ({attempt + 1} 回目)")
            mode = np.array(va["x"].data)[:, worst].real.reshape(-1, 3)
            coords = (np.array(coords) + 0.3 * mode / np.linalg.norm(mode, axis=1).max()).tolist()
        freqs = [max(abs(omega[i]), 1.0) for i in vib if i not in imag]
        return {"coords": coords, "freqs_cm": [float(f) for f in freqs], "n_imag": len(imag), "n_retry": attempt}

    def optimize(self, symbols, coords, mult: int) -> list[list[float]]:
        self._reset(mult)
        mol = self._molecule(symbols, coords, mult)
        self.psi4.optimize(self.s.geometry, molecule=mol)
        return self._coords(mol)

    def energy(self, level: str, symbols, coords, mult: int) -> float:
        self._reset(mult)
        if "cc" in level.split("/")[0]:
            self.psi4.set_options({"freeze_core": True, "cc_type": "df", "mp2_type": "df"})
        mol = self._molecule(symbols, coords, mult)
        n_electrons = sum(int(mol.Z(i)) for i in range(mol.natom()))
        if level.startswith("dlpno-") and n_electrons <= 2:
            level = level[len("dlpno-"):]     # H2 は電子対が 1 つしかなく、DLPNO では Psi4 が異常終了する
        return float(self.psi4.energy(level, molecule=mol))


def is_linear(coords) -> bool:
    c = np.asarray(coords, float)
    if len(c) == 1:
        return False
    s = np.linalg.svd(c - c.mean(axis=0), compute_uv=False)
    return bool(s[1] < 0.01)


def compute(smiles: str, levels: list[str], engine, state: dict, save, log=print) -> dict:
    """1 分子を計算して state を更新する. engine は差し替え可能 (テスト用)."""
    mult = multiplicity(smiles)

    def timed(label, fn):
        t0 = time.time()
        out = fn()
        state.setdefault("seconds", {})[label] = round(time.time() - t0, 1)
        log(f"  {label}: {state['seconds'][label]:.0f} 秒")
        return out

    if "symbols" not in state:
        symbols, coords, n = timed("配座", lambda: engine.pick_conformer(smiles, mult))
        state.update(smiles=smiles, multiplicity=mult, symbols=list(symbols),
                     start=np.asarray(coords).tolist(), n_conformers_compared=n)
        save(state)
    symbols = state["symbols"]
    if "freqs_cm" not in state:
        if len(symbols) == 1:
            state.update(coords_freq=state["start"], freqs_cm=[], n_imag=0, n_retry=0, linear=False)
        else:
            m = timed("振動数", lambda: engine.minimum(symbols, state["start"], mult, log))
            state.update(coords_freq=m["coords"], freqs_cm=m["freqs_cm"], n_imag=m["n_imag"],
                         n_retry=m["n_retry"], linear=is_linear(m["coords"]))
        save(state)
    if "coords" not in state:
        state["coords"] = (state["coords_freq"] if len(symbols) == 1
                           else timed("構造最適化", lambda: engine.optimize(symbols, state["coords_freq"], mult)))
        save(state)
    for lv in levels:
        if lv not in state.setdefault("energies", {}):
            state["energies"][lv] = timed(lv, lambda: engine.energy(lv, symbols, state["coords"], mult))
            save(state)
    return state


def to_xyz(state: dict) -> str:
    body = "\n".join(f"{s} {x:.8f} {y:.8f} {z:.8f}" for s, (x, y, z) in zip(state["symbols"], state["coords"]))
    return f"{len(state['symbols'])}\n{state['smiles']}\n{body}\n"
