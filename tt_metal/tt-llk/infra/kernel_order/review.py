# SPDX-FileCopyrightText: © 2026 EazyHood
#
# SPDX-License-Identifier: Apache-2.0

"""Join an offline corpus run to its reviewed diagnostics. Reject stale classifications."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from corpus import HERE, PIN, digest, load_snapshot, summarize
from protocol import THREADS

IDENTITY = ("id", "thread", "arch", "kind", "path")
DIAGNOSTIC = ("rule", "severity", "at", "prior", "message")
LEDGER = ("id", "thread", "sha256", "verdict", "note")
CONTROLS = {"negative", "context"}


def fingerprint(unit, finding):
    fields = [unit[k] for k in IDENTITY] + [finding[k] for k in DIAGNOSTIC]
    return digest(json.dumps(fields, separators=(",", ":")).encode())


def index_units(configs, units):
    expected = {(c["id"], t): c for c in configs for t in THREADS}
    found = {}
    for r in units:
        key = r["id"], r["thread"]
        if key in found or key not in expected:
            raise ValueError(f"duplicate or unexpected unit {key}")
        cfg = expected[key]
        if any(
            r[k] != cfg[k] for k in ("arch", "path", "index", "kind", "variant")
        ) or r.get("anchor") != cfg.get("anchor"):
            raise ValueError(f"unit identity changed {key}")
        if "analysis_error" in r or r.get("gaps"):
            raise ValueError(f"incomplete analysis {key}")
        if "compile_error" in r:
            if not r["compile_error"] or any(
                k in r for k in ("findings", "event_sites", "calls", "unknown")
            ):
                raise ValueError(f"inconsistent compiler result {key}")
        elif any(
            not isinstance(r.get(k), list)
            for k in ("calls", "gaps", "unknown", "findings")
        ) or len(r["calls"]) != r.get("event_sites"):
            raise ValueError(f"incomplete result {key}")
        found[key] = r
    if len(found) != len(expected):
        raise ValueError(f"missing {len(expected)-len(found)} units")
    return found


def join(index, ledger, notes):
    pending = {}
    used = set()
    for x in ledger:
        key = x["id"], x["thread"], x["sha256"]
        note = notes.get(x["note"])
        if None in x or key in pending or x["verdict"] not in ("TP", "FP"):
            raise ValueError(f"invalid review {key}")
        if (
            not note
            or note["verdict"] != x["verdict"]
            or not note["reason"].strip()
            or not note["basis"].strip()
        ):
            raise ValueError(f"missing or conflicting decision {key}")
        pending[key] = x
        used.add(x["note"])
    if used != set(notes):
        raise ValueError("unused review notes")
    output = []
    for (uid, thread), r in sorted(index.items()):
        if r["kind"] in CONTROLS:
            continue
        for f in r.get("findings", ()):
            sha = fingerprint(r, f)
            key = uid, thread, sha
            x = pending.pop(key, None)
            if x is None:
                raise ValueError(f"unreviewed or duplicate finding {key} at {f['at']}")
            output.append(
                {
                    **{k: r[k] for k in IDENTITY},
                    **{k: f[k] for k in DIAGNOSTIC},
                    "sha256": sha,
                    "note": x["note"],
                    **notes[x["note"]],
                }
            )
    if pending:
        raise ValueError(f"{len(pending)} reviews have no matching finding")
    return output


def coverage_digest(index):
    # Do not depend on compiler timings, temporary folder names or diagnostic
    # wording in stderr. Include all controls and unknowns in the coverage check.
    records = []
    for k, r in sorted(index.items()):
        records.append(
            [
                *k,
                "compile_error" in r,
                r.get("event_sites"),
                sorted((s["at"], s["llk"]) for s in r.get("calls", ())),
                sorted(r.get("external_reads", ())),
                sorted(r.get("callback_contracts", ())),
                sorted(fingerprint(r, f) for f in r.get("unknown", ())),
                sorted(fingerprint(r, f) for f in r.get("findings", ())),
            ]
        )
    return digest(json.dumps(records, separators=(",", ":")).encode())


def rates(rows):
    fp = sum(x["verdict"] == "FP" for x in rows)
    return {
        "TP": len(rows) - fp,
        "FP": fp,
        "FP_over_reports": round(fp / len(rows), 6) if rows else None,
    }


def stats(rows):
    return {
        "all": rates(rows),
        "by_severity": {
            s: rates([x for x in rows if x["severity"] == s])
            for s in ("error", "warning")
        },
        "by_rule": {
            k: rates([x for x in rows if (x["rule"] + "." + x["severity"]) == k])
            for k in sorted({x["rule"] + "." + x["severity"] for x in rows})
        },
        "by_basis": dict(sorted(Counter(x["basis"] for x in rows).items())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", type=Path, help="directory produced by an unfiltered corpus.py run"
    )
    parser.add_argument(
        "--csv", type=Path, help="write the expanded per-finding review"
    )
    args = parser.parse_args()
    snapshot = load_snapshot(HERE / "corpus.json.gz")
    with (args.run / "units.jsonl").open(encoding="utf-8") as stream:
        index = index_units(snapshot["configs"], map(json.loads, stream))
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    kinds = {r["kind"] for r in index.values()}
    if (
        summary["snapshot"] != PIN
        or summary["revision"] != snapshot["revision"]
        or summary["by_kind"]
        != {k: summarize([r for r in index.values() if r["kind"] == k]) for k in kinds}
        or summary["primary"]
        != summarize([r for r in index.values() if r["kind"] not in CONTROLS])
    ):
        raise ValueError("run summary does not match units or snapshot")
    book = json.loads((HERE / "decisions.json").read_text(encoding="utf-8"))
    with (HERE / "triage.csv").open(encoding="utf-8", newline="") as stream:
        ledger = csv.DictReader(stream)
        if ledger.fieldnames != list(LEDGER):
            raise ValueError("wrong review columns")
        rows = join(index, ledger, book["notes"])
    if coverage_digest(index) != book["coverage_sha256"]:
        raise ValueError("compilation, event, control or unknown coverage changed")
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(
                out,
                fieldnames=[
                    *IDENTITY,
                    *DIAGNOSTIC,
                    "sha256",
                    "note",
                    "verdict",
                    "basis",
                    "reason",
                ],
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({"seconds": summary["seconds"], **stats(rows)}, indent=2))


if __name__ == "__main__":
    main()
