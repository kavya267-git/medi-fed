#!/usr/bin/env python3
"""How often the update screening (Isolation Forest) flags honest updates.

Runs honest FedAvg rounds of each modality on the simulated demo hospitals: in-process nodes, the platform's
models (ML_BACKEND, PyTorch by default), a throwaway database and storage in a temporary folder. Nothing is
tampered with, so every flag is a false alarm. An update is scored once MIN_HISTORY earlier updates of the same
model exist (the first five rounds of four hospitals are never scored).

    python scripts/screening_false_flags.py --rounds 15 --seeds 0 1
    python scripts/screening_false_flags.py --rounds 15 --seeds 0 --modalities ehr diabetes

Writes one row per scored update to --out (CSV) and prints the false-flag rate per modality.
"""

from __future__ import annotations

import argparse
import csv
import os
import secrets
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]
os.environ.setdefault("ML_BACKEND", "pytorch")

MODALITIES = ("ehr", "ecg", "xray", "diabetes")


def run_seed(seed: int, rounds: int, modalities, log) -> list:
    from app.config import Settings
    from app.services.context import bootstrap, build_context

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        settings = Settings(
            demo_mode=True,
            hospital_nodes="in-process",
            seed=seed,
            auth_provider="demo",
            demo_jwt_secret=secrets.token_hex(32),
            node_token_secret=secrets.token_hex(16),
            database_url=f"sqlite:///{(tmp / 'screening.db').as_posix()}",
            model_storage_path=tmp / "models",
            hospital_data_root=tmp / "hospitals",
            demo_step_delay_seconds=0.0,
        )
        ctx = build_context(settings)
        bootstrap(ctx)
        try:
            for modality in modalities:
                for number in range(1, rounds + 1):
                    started = time.perf_counter()
                    created = ctx.coordinator.start_round(modality, ctx.hospitals.list_raw(), "screening-check")
                    ctx.nodes.run_round(created["id"])
                    status = ctx.coordinator.get_round(created["id"])["status"]
                    log(f"seed {seed} {modality} round {number}: {status} ({time.perf_counter() - started:.1f} s)")
                    if status != "COMPLETED":
                        raise SystemExit(
                            f"seed {seed} {modality} round {number} ended {status}: the rate needs every round to "
                            "complete. Read the error above (a full disk is a common cause) and run it again."
                        )
                updates = ctx.db.fetch_all(
                    "SELECT round_id, hospital_id, screening FROM model_updates WHERE modality = :m ORDER BY received_at",
                    {"m": modality},
                )
                for update in updates:
                    screening = update["screening"] or {}
                    if screening.get("scored"):
                        rows.append({
                            "seed": seed,
                            "modality": modality,
                            "round_id": update["round_id"],
                            "hospital_id": update["hospital_id"],
                            "history_size": screening["history_size"],
                            "score": round(float(screening["score"]), 4),
                            "relative_norm": round(float(screening["relative_norm"]), 4),
                            "cosine_distance": round(float(screening["cosine_distance"]), 4),
                            "flagged": bool(screening["flagged"]),
                        })
        finally:
            ctx.close()
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--modalities", nargs="+", default=list(MODALITIES), choices=MODALITIES)
    parser.add_argument("--out", type=Path, default=ROOT / "experiments" / "results" / "screening_honest" / "scores.csv")
    args = parser.parse_args()

    from app.federated.screening import MIN_HISTORY, SCORE_THRESHOLD

    rows = []
    for seed in args.seeds:
        rows += run_seed(seed, args.rounds, args.modalities, log=lambda line: print(line, flush=True))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["seed"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nHonest updates only; scored once {MIN_HISTORY} earlier updates exist; flagged above {SCORE_THRESHOLD}.")
    print(f"ML backend {os.environ['ML_BACKEND']}, {args.rounds} rounds per modality, seeds {args.seeds}.\n")
    print("| Modality | Scored | Flagged | Share flagged | Highest score | Hospitals flagged (times) |")
    print("| --- | --- | --- | --- | --- | --- |")
    for modality in args.modalities:
        mine = [r for r in rows if r["modality"] == modality]
        flagged = [r for r in mine if r["flagged"]]
        by_hospital = {}
        for r in flagged:
            by_hospital[r["hospital_id"]] = by_hospital.get(r["hospital_id"], 0) + 1
        share = f"{len(flagged) / len(mine):.0%}" if mine else "n/a"
        highest = f"{max(r['score'] for r in mine):.2f}" if mine else "n/a"
        who = ", ".join(f"{h} ({n})" for h, n in sorted(by_hospital.items())) or "none"
        print(f"| {modality} | {len(mine)} | {len(flagged)} | {share} | {highest} | {who} |")
    print(f"\nRows: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
