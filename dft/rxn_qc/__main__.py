"""python -m rxn_qc {run,estimate} job.yaml --out <フォルダまたは gs://...>"""
from __future__ import annotations

import argparse
import sys

from . import job, runner


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rxn_qc", description=__doc__)
    ap.add_argument("mode", choices=["run", "estimate", "species"], help="species は run が内部で使う")
    ap.add_argument("job", help="job.yaml (ローカルまたは gs://)")
    ap.add_argument("--out", default="out")
    ap.add_argument("--machine", default="n2-highcpu-32", help="estimate 用のマシンタイプ")
    ap.add_argument("--smiles", help=argparse.SUPPRESS)
    ap.add_argument("--threads", type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument("--memory-gb", type=float, default=2.0, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.mode == "estimate":
        print(job.estimate(job.load(a.job), a.machine))
        return 0
    if a.mode == "species":
        runner.compute_species(a.job, a.smiles, a.out, a.threads, a.memory_gb)
        return 0
    payload = runner.run(a.job, a.out)
    # 失敗した反応があれば 1 を返し、Vertex AI のジョブ一覧で気付けるようにする
    return 1 if any("error" in r for r in payload["results"]) else 0


if __name__ == "__main__":
    sys.exit(main())
