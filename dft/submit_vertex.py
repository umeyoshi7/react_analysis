"""job.yaml を GCS に置き、Vertex AI カスタムジョブとして投入する.

    python dft/submit_vertex.py run jobs/my_job.yaml \\
        --project my-project --region asia-northeast1 \\
        --bucket gs://my-bucket/hf-dft \\
        --image asia-northeast1-docker.pkg.dev/my-project/hf-dft/hf-dft:latest \\
        --machine-type n2-highmem-32 --spot

mode は次の 3 つ:
    run        化合物ごとの ΔHf° (hf_dft, PySCF)
    calibrate  run 用の校正 (hf_dft, PySCF)
    reaction   反応の前後の差から反応熱を計算 (rxn_qc, Psi4)。--image には Dockerfile.psi4 のイメージを指定する

結果は <bucket>/<job_name>/<タイムスタンプ>/ 以下に保存される。校正ファイルは
<bucket>/calibration/ に置き、run ジョブは job.yaml の `calibration:` でそれを指す。
途中で止まったジョブは --resume に前回の保存先を渡すと、計算済みの分子を飛ばして続きから計算する。
--dry-run を付けると、投入内容と費用の見積もりを表示するだけで何も送らない。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hf_dft import cost, runner, storage  # noqa: E402
from rxn_qc import job as rxn_job  # noqa: E402


def build_worker_pool(image: str, machine_type: str, args: list[str], threads: int,
                      disk_gb: int) -> list[dict]:
    return [{
        "machine_spec": {"machine_type": machine_type},
        "replica_count": 1,
        "container_spec": {
            "image_uri": image,
            "args": args,
            "env": [{"name": "OMP_NUM_THREADS", "value": str(threads)}],
        },
        "disk_spec": {"boot_disk_type": "pd-ssd", "boot_disk_size_gb": disk_gb},
    }]


def _prepare_hf(ap, a, machine: str) -> dict:
    """hf_dft のジョブ定義を読み、スレッド数を補って見積もりを表示する."""
    job = runner.load_job(str(a.job))
    if machine not in cost.MACHINES:
        print(f"注意: {machine} は見積もり表にありません (見積もりは省略)")
        return job
    vcpu = cost.MACHINES[machine][0]
    if job["resources"].get("threads", vcpu) > vcpu:
        ap.error(f"resources.threads が vCPU 数 ({vcpu}) を超えています")
    job["resources"].setdefault("threads", vcpu)
    if a.mode == "run":
        print(runner.run_estimate(job, machine))
    return job


def _prepare_reaction(ap, a, machine: str) -> dict:
    """rxn_qc のジョブ定義を検査し、スレッド数を補って見積もりを表示する."""
    raw = rxn_job.load(str(a.job)).raw
    raw.setdefault("job_name", "rxn-qc")
    raw["resources"] = dict(raw.get("resources") or {})
    vcpu = rxn_job.TOKYO_USD_PER_H.get(machine, (None, None))[0]
    if vcpu is None:
        print(f"注意: {machine} は価格表にありません (費用の見積もりは省略)")
    elif raw["resources"].get("threads", vcpu) > vcpu:
        ap.error(f"resources.threads が vCPU 数 ({vcpu}) を超えています")
    else:
        raw["resources"].setdefault("threads", vcpu)
    print(rxn_job.estimate(rxn_job.parse(raw), machine))
    return raw


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "calibrate", "reaction"])
    ap.add_argument("job", type=Path, help="ローカルの job.yaml")
    ap.add_argument("--project", required=True)
    ap.add_argument("--region", default="asia-northeast1")
    ap.add_argument("--bucket", required=True, help="結果とジョブ定義の置き場 (gs://bucket/prefix)")
    ap.add_argument("--image", required=True, help="Artifact Registry 上の実行イメージ")
    ap.add_argument("--machine-type", default=None,
                    help="省略時は reaction が n2-highcpu-32、それ以外が n2-highmem-32")
    ap.add_argument("--service-account", default=None)
    ap.add_argument("--spot", action="store_true", help="Spot VM を使う (安いが中断されうる。中断時は自動再実行し、計算済みの化合物は飛ばす)")
    ap.add_argument("--timeout-hours", type=float, default=None,
                    help="実行時間の上限。省略時は指定しない (Vertex AI 側の既定の 7 日が適用される)")
    ap.add_argument("--disk-gb", type=int, default=200)
    ap.add_argument("--resume", default=None, metavar="GS_URI",
                    help="前回の保存先 (gs://.../<job_name>/<タイムスタンプ>)。続きから計算する")
    ap.add_argument("--wait", action="store_true", help="完了まで待つ")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if not storage.is_gcs(a.bucket):
        ap.error("--bucket は gs:// で始めてください")

    if a.resume and (a.mode == "calibrate" or not storage.is_gcs(a.resume)):
        ap.error("--resume は run / reaction で、gs:// の保存先を指定してください")

    machine = a.machine_type or ("n2-highcpu-32" if a.mode == "reaction" else "n2-highmem-32")
    if a.mode == "reaction":
        job = _prepare_reaction(ap, a, machine)
    else:
        job = _prepare_hf(ap, a, machine)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = a.resume.rstrip("/") if a.resume else storage.join(a.bucket, job["job_name"], stamp)
    job_uri = storage.join(base, "job.yaml")
    out_uri = storage.join(a.bucket, "calibration") if a.mode == "calibrate" else storage.join(base, "out")
    args = ["run" if a.mode == "reaction" else a.mode, job_uri, "--out", out_uri]
    pool = build_worker_pool(a.image, machine, args, int(job["resources"].get("threads", 1)), a.disk_gb)

    print(f"ジョブ定義: {job_uri}\n結果の保存先: {out_uri}\nコンテナ引数: {args}\n"
          f"マシン: {machine} {'(Spot)' if a.spot else '(オンデマンド)'}\n"
          f"時間の上限: {f'{a.timeout_hours:g} 時間' if a.timeout_hours else '指定なし (Vertex AI の既定で 7 日)'}")
    if a.dry_run:
        print("--dry-run のため送信しません")
        return 0

    import yaml
    storage.write_text(job_uri, yaml.safe_dump(job, allow_unicode=True, sort_keys=False))

    from google.cloud import aiplatform
    from google.cloud.aiplatform.compat.types import custom_job as gca

    aiplatform.init(project=a.project, location=a.region, staging_bucket=a.bucket)
    cj = aiplatform.CustomJob(
        display_name=f"hf-dft-{a.mode}-{job['job_name']}-{stamp}"[:120],
        worker_pool_specs=pool,
        base_output_dir=base,
        labels={"app": "hf-dft", "mode": a.mode},
    )
    cj.submit(
        service_account=a.service_account,
        timeout=int(a.timeout_hours * 3600) if a.timeout_hours else None,
        restart_job_on_worker_restart=a.spot,
        scheduling_strategy=gca.Scheduling.Strategy.SPOT if a.spot else None,
    )
    print(f"投入しました: {cj.resource_name}")
    print(f"コンソール: https://console.cloud.google.com/vertex-ai/training/custom-jobs?project={a.project}")
    if a.wait:
        cj.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main())
