"""分子ごとに別プロセスで計算し、結果をまとめて保存する.

1 分子 = 1 プロセスにしているのは、メモリ不足などで 1 つが落ちても残りを続けるため。
保存先はローカルでも gs:// でもよい。計算済みの分子は飛ばす。
"""
from __future__ import annotations

import csv
import functools
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hf_dft import storage

from . import job as jobmod
from .reaction import combine

_log = functools.partial(print, flush=True)      # Vertex AI や Colab で進み具合がすぐ見えるようにする


def _state_path(out: str, key: str) -> str:
    return storage.join(out, "species", f"{key}.json")


def _load_state(out: str, key: str) -> dict:
    path = _state_path(out, key)
    return json.loads(storage.read_text(path)) if storage.exists(path) else {}


def _done(state: dict, levels: list[str]) -> bool:
    return "coords" in state and all(lv in state.get("energies", {}) for lv in levels)


def total_memory_gb() -> float:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9


def compute_species(job_path: str, smiles: str, out: str, threads: int, memory_gb: float) -> None:
    """子プロセスで 1 分子を計算する."""
    from .engine import Engine, compute, to_xyz
    job = jobmod.load(job_path)
    key, levels = job.key(smiles), job.species()[smiles]
    state = _load_state(out, key)

    def save(s: dict) -> None:
        storage.write_text(_state_path(out, key), json.dumps(s, ensure_ascii=False, indent=1))

    with tempfile.TemporaryDirectory(prefix="psi_") as tmp:
        os.environ["PSI_SCRATCH"] = tmp
        log_path = str(Path(tmp) / "psi4.log")
        try:
            compute(smiles, levels, Engine(job.settings, threads, memory_gb, log_path), state, save,
                    log=lambda m: print(f"[{key}]{m}", flush=True))
            storage.write_text(storage.join(out, "structures", f"{key}.xyz"), to_xyz(state))
        except Exception:
            if os.path.exists(log_path):
                storage.write_text(storage.join(out, "logs", f"{key}.log"),
                                   Path(log_path).read_text(encoding="utf-8", errors="replace"))
            raise


def run(job_path: str, out: str, spawn=None, log=_log) -> dict:
    job = jobmod.load(job_path)
    workers = max(1, int(job.resources.get("workers", 1)))
    threads = max(1, int(job.resources.get("threads") or os.cpu_count() or 1) // workers)
    species = job.species()
    todo = [s for s, lv in species.items() if not _done(_load_state(out, job.key(s)), lv)]
    todo.sort(key=jobmod.basis_size, reverse=True)      # 大きい分子から始めると、待ち時間が減る
    log(f"反応 {len(job.reactions)} 件、分子 {len(species)} 個 (計算済み {len(species) - len(todo)} 個)、"
        f"同時に {workers} 個、各 {threads} スレッド")
    failures: dict[str, str] = {}

    if spawn is None:
        # Psi4 は指定より多く使う (199 基底関数の振動数計算で、1.5 GB の指定に対し実測 3.4 GB) ため、半分に抑える
        memory = float(job.resources.get("memory_gb") or 0.5 * total_memory_gb()) / workers

        def spawn(smiles: str) -> str | None:
            cmd = [sys.executable, "-m", "rxn_qc", "species", job_path, "--out", out, "--smiles", smiles,
                   "--threads", str(threads), "--memory-gb", f"{memory:.2f}"]
            p = subprocess.run(cmd, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
            if p.returncode == 0:
                return None
            if p.returncode in (-9, 137):
                return "メモリ不足で停止した可能性があります (強制終了)。workers を減らすか、メモリの多いマシンを使ってください。"
            if p.returncode < 0:
                return f"Psi4 が異常終了しました (シグナル {-p.returncode})"
            return (p.stderr.strip().splitlines() or [f"終了コード {p.returncode}"])[-1][:500]

    def one(smiles: str) -> None:
        t0 = time.time()
        log(f"開始: {smiles} ({job.key(smiles)})")
        err = spawn(smiles)
        if err:
            failures[smiles] = err
        log(f"{'失敗' if err else '完了'}: {smiles} ({(time.time() - t0) / 60:.1f} 分){' ' + err if err else ''}")

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    return summarize(job, out, failures, log)


def summarize(job: jobmod.Job, out: str, failures: dict[str, str], log=_log) -> dict:
    states = {s: _load_state(out, job.key(s)) for s in job.species()}
    results = []
    for r in job.reactions:
        need = job.levels + ([job.check_level] if r.check else [])
        missing = [c for _, c in r.terms() if not _done(states[c.smiles], need)]
        if missing:
            results.append({"id": r.id, "name": r.name, "error": "; ".join(
                f"{c.name}: {failures.get(c.smiles, '未計算')}" for c in missing)})
            continue
        try:
            results.append(combine(r, job, states))
        except Exception as exc:                       # 1 反応の失敗で残りを止めない
            log(traceback.format_exc())
            results.append({"id": r.id, "name": r.name, "error": f"{type(exc).__name__}: {exc}"})
    payload = {"job_name": job.job_name, "program": "psi4", "levels": job.levels, "check_level": job.check_level,
               "settings": vars(job.settings), "results": results}
    storage.write_text(storage.join(out, "results.json"), json.dumps(payload, ensure_ascii=False, indent=2))
    storage.write_text(storage.join(out, "results.csv"), to_csv(results, job))
    log("\n" + to_text(results))
    log(f"\n保存先: {storage.join(out, 'results.json')}")
    return payload


def to_csv(results: list[dict], job: jobmod.Job) -> str:
    levels = job.levels + ([job.check_level] if job.check_level else [])
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["id", "name", "dH298_kJ_mol", "uncertainty_kJ", *levels, "spread_kJ", "dCp298_J_molK",
                "dH_ref_kJ_mol", "error_kJ", "derived_smiles", "derived_hf_kJ_mol", "derived_unc_kJ", "warnings"])

    def f(x):
        return "" if x is None else f"{x:.1f}"

    for r in results:
        if "error" in r:
            w.writerow([r["id"], r["name"]] + [""] * (len(levels) + 9) + [r["error"]])
            continue
        a = r.get("app_input", {})
        w.writerow([r["id"], r["name"], f(r["dH298_kJ_mol"]), f(r["uncertainty_kJ"]),
                    *[f(r["dH298_by_level"].get(lv)) for lv in levels], f(r["spread_kJ"]), f(r["dCp298_J_molK"]),
                    f(r.get("dH_ref_kJ_mol")), f(r.get("error_kJ")), a.get("smiles", ""), f(a.get("hf_kJ_mol")),
                    f(a.get("uncertainty_kJ")), " | ".join(r["warnings"])])
    return buf.getvalue()


def to_text(results: list[dict]) -> str:
    lines = ["===== 反応熱 (気相, 298.15 K) ====="]
    errors = []
    for r in results:
        if "error" in r:
            lines.append(f"{r['name']}: 計算できませんでした ({r['error']})")
            continue
        text = f"{r['name']}: ΔH = {r['dH298_kJ_mol']:+.1f} ± {r['uncertainty_kJ']:.0f} kJ/mol"
        if "dH_ref_kJ_mol" in r:
            text += f" (文献 {r['dH_ref_kJ_mol']:+.1f}、差 {r['error_kJ']:+.1f})"
            errors.append(r)
        lines.append(text)
        lines.append("    " + "、".join(f"{lv}: {v:+.1f}" for lv, v in r["dH298_by_level"].items()))
        if "app_input" in r:
            a = r["app_input"]
            lines.append(f"    {a['name']} の ΔHf° = {a['hf_kJ_mol']:+.1f} ± {a['uncertainty_kJ']:.0f} kJ/mol (逆算)")
        lines += [f"    注意: {w}" for w in r["warnings"]]
    if len(errors) >= 2:
        mae = sum(abs(r["error_kJ"]) for r in errors) / len(errors)
        wrong = [r["name"] for r in errors if r["dH298_kJ_mol"] * r["dH_ref_kJ_mol"] < 0]
        lines.append(f"検証 {len(errors)} 反応: 平均誤差 {mae:.1f} kJ/mol、符号の誤り {len(wrong)} 件"
                     + (f" ({'、'.join(wrong)})" if wrong else ""))
    return "\n".join(lines)
