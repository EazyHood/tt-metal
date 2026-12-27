# SPDX-FileCopyrightText: © 2026 EazyHood
#
# SPDX-License-Identifier: Apache-2.0

"""Compile a pinned, trusted corpus offline and record one result per target thread."""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import re
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from analyze import analyze_text, unit_inputs
from protocol import THREADS, check_sanitizer, load_rules
from sfpi_cfg import original_bindings

HERE = Path(__file__).resolve().parent
PIN = "708c1c8717b4d177f54c6ae6c8bb052f25538827cacc1b15888add3eaf8dea01"
NAMES = {
    "defines_generated.h",
    "chlkc_descriptors.h",
    "kernel_args_generated.h",
    "kernel_bindings_generated.h",
    "named_ct_arg_map_generated.h",
    "named_args_generated.h",
    "chlkc_math.cpp",
    "chlkc_unpack.cpp",
    "chlkc_pack.cpp",
    "fragment.cpp",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_snapshot(path):
    # The snapshot contains C++ and compiler arguments. It is executable build
    # input, so do not read new submissions or artifact URLs from a PR.
    raw = path.read_bytes()
    if digest(raw) != PIN:
        raise ValueError(
            "unrecognized corpus input, review and pin a new snapshot first"
        )
    data = json.loads(gzip.decompress(raw))
    if data["schema"] != 1:
        raise ValueError("unsupported snapshot")
    configs = data["configs"]
    if not configs or len({r["id"] for r in configs}) != len(configs):
        raise ValueError("empty corpus or duplicate IDs")
    for row in configs:
        if not re.fullmatch("[0-9a-f]{16}", row["id"]) or row["arch"] not in (
            "bh",
            "wh",
        ):
            raise ValueError("bad configuration ID or target")
        if set(row["files"]) - NAMES:
            raise ValueError("unexpected file in generated inputs")
        if row["path"] not in data["source_sha256"]:
            raise ValueError("missing kernel fingerprint")
    return data


def verify_checkout(data, repo, compiler):
    if digest(compiler.read_bytes()) != data["driver_sha256"]:
        raise ValueError(
            "SFPI driver differs from the one used to collect the snapshot"
        )
    for name, expected in data["source_sha256"].items():
        p = (repo / name).resolve()
        if not p.is_relative_to(repo) or digest(p.read_bytes()) != expected:
            raise ValueError(f"kernel source differs from the snapshot: {name}")
    header = repo / "tt_metal/tt-llk/tools/include/sanitizer/operation.h"
    check_sanitizer(load_rules(), header.read_text(encoding="utf-8"))


def materialize(root, data, row, repo):
    path = repo / row["path"]
    for name, ref in row["files"].items():
        text = (
            data["blobs"][ref].replace("$KERNEL", str(path)).replace("$REPO", str(repo))
        )
        (root / name).write_text(text, encoding="utf-8")


def command(data, row, repo, sfpi, i):
    # Expand the normalized SFPI argv directly. Do not evaluate a shell command.
    substitutions = {
        "$REPO": str(repo),
        "$SFPI": str(sfpi),
        "$SOURCE": str((repo / row["path"]).parent) if "anchor" not in row else "..",
        "$THREAD": THREADS[i],
        "$TRISC": str(i),
        "$PROCESSOR": str(i + 2),
        "$FULL": row.get("fullname", ""),
        "$CTA": row.get("cta", ""),
    }
    return [
        re.sub(r"\$[A-Z]+", lambda m: substitutions[m[0]], word)
        for word in data["flags"][row["flags"]]
    ]


def worker_init(data, repo, sfpi, work, cache):
    global ENV
    ENV = (data, repo, sfpi, work, cache, load_rules())


def clean_log(text, repo, sfpi, root):
    return (
        text.replace(str(root), "$BUILD")
        .replace(str(sfpi), "$SFPI")
        .replace(str(repo) + "/", "")
    )


def run_config(row):
    data, repo, sfpi, work, cache, rules = ENV
    cc = sfpi / "compiler/bin/riscv-tt-elf-g++"
    out = []
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        root = Path(tmp)
        materialize(root, data, row, repo)
        for i, thread in enumerate(THREADS):
            result = {
                k: row[k] for k in ("id", "index", "path", "kind", "arch", "variant")
            }
            if "anchor" in row:
                result["anchor"] = row["anchor"]
            result["thread"] = thread
            out.append(result)
            folder = root / f"trisc{i}"
            folder.mkdir()
            argv = command(data, row, repo, sfpi, i)
            argv.append("-save-temps=obj")
            (folder / "argv.json").write_text(json.dumps(argv), encoding="utf-8")
            start = time.perf_counter()
            try:
                cp = subprocess.run(
                    [cc, *argv],
                    cwd=folder,
                    capture_output=True,
                    timeout=120,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                result["compile_error"] = "SFPI timed out"
                result["compile_s"] = round(time.perf_counter() - start, 5)
                continue
            result["compile_s"] = round(time.perf_counter() - start, 5)
            if cp.returncode or not (folder / "trisck.o").is_file():
                log = clean_log(
                    (cp.stderr + cp.stdout).decode(errors="replace"), repo, sfpi, root
                )
                errors = [s for s in log.splitlines() if "error:" in s]
                result["compile_error"] = (
                    errors[0] if errors else log[:600]
                ) or "no TRISC object"
                result["returncode"] = cp.returncode
                if cache:
                    (cache / f"{row['id']}-{i}.log").write_text(log, encoding="utf-8")
                continue
            try:
                before = time.perf_counter()
                cfg, arrays = unit_inputs(root, row["arch"], i)
                original = ""
                if (
                    "*.LC" in cfg
                    or "DataflowBuffer::DataflowBuffer<" in cfg
                    or "DFBBindingToken<" in cfg
                ):
                    original = original_bindings(
                        (folder / "sfpi.original").read_text(encoding="utf-8")
                    )
                if cache:
                    # Keep the data the checker consumes, never the object file.
                    key = f"{row['id']}-{i}.json.gz"
                    with gzip.open(
                        cache / key, "wt", encoding="utf-8", compresslevel=1
                    ) as stream:
                        json.dump([cfg, arrays, original], stream)
                result.update(
                    analyze_text(cfg, rules, row["arch"], thread, arrays, original)
                )
            except (OSError, ValueError, RecursionError) as exc:
                result["analysis_error"] = clean_log(str(exc), repo, sfpi, root)
            result["analysis_s"] = round(time.perf_counter() - before, 5)
    return out


def summarize(records):
    return {
        "configs": len({r["id"] for r in records}),
        "sources": len({r["index"] for r in records}),
        "paths": len({r["path"] for r in records}),
        "units": len(records),
        "compile_errors": sum("compile_error" in r for r in records),
        "analysis_errors": sum("analysis_error" in r for r in records),
        "units_with_gaps": sum(bool(r.get("gaps")) for r in records),
        "units_with_unknowns": sum(bool(r.get("unknown")) for r in records),
        "units_with_events": sum(bool(r.get("event_sites")) for r in records),
        "by_rule": dict(
            collections.Counter(
                f["rule"] for r in records for f in r.get("findings", ())
            )
        ),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=HERE / "../../../..")
    ap.add_argument("--sfpi", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, default=HERE / "corpus.json.gz")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument(
        "--cache",
        action="store_true",
        help="retain compressed CFGs for rule development",
    )
    ap.add_argument("--arch", choices=("bh", "wh"))
    ap.add_argument("--source", help="restrict to a substring in the source path")
    ap.add_argument(
        "--kind",
        choices=(
            "profile",
            "factory",
            "reconstructed",
            "embedded",
            "negative",
            "context",
        ),
    )
    args = ap.parse_args()
    start = time.perf_counter()
    repo, sfpi = args.repo.resolve(), args.sfpi.resolve()
    data = load_snapshot(args.snapshot)
    verify_checkout(data, repo, sfpi / "compiler/bin/riscv-tt-elf-g++")
    rows = [
        r
        for r in data["configs"]
        if (not args.arch or r["arch"] == args.arch)
        and (not args.source or args.source in r["path"])
        and (not args.kind or args.kind == r["kind"])
    ]
    if not rows or args.jobs < 1:
        ap.error("empty selection or invalid job count")
    args.out.mkdir(parents=True, exist_ok=False)
    cache = args.out / "cache" if args.cache else None
    if cache:
        cache.mkdir()
    completed = []
    print(f"Starting {len(rows)} configurations on {args.jobs} workers", flush=True)
    with (
        ProcessPoolExecutor(
            max_workers=args.jobs,
            initializer=worker_init,
            initargs=(data, repo, sfpi, args.work, cache),
        ) as pool,
        (args.out / "units.jsonl").open("w", encoding="utf-8") as report,
    ):
        for n, batch in enumerate(pool.map(run_config, rows), 1):
            for item in batch:
                report.write(json.dumps(item, separators=(",", ":")) + "\n")
                completed.append({k: v for k, v in item.items() if k != "calls"})
            if n % 50 == 0 or n == len(rows):
                report.flush()
                print(
                    n,
                    "/",
                    len(rows),
                    round(time.perf_counter() - start, 2),
                    "s",
                    flush=True,
                )
    if len({(r["id"], r["thread"]) for r in completed}) != 3 * len(rows):
        raise ValueError("incomplete result matrix")
    primary = [r for r in completed if r["kind"] not in {"context", "negative"}]
    summary = {
        "revision": data["revision"],
        "snapshot": PIN,
        "jobs": args.jobs,
        "seconds": round(time.perf_counter() - start, 4),
        "cache": args.cache,
        "primary": summarize(primary),
        "by_kind": {
            k: summarize([r for r in completed if r["kind"] == k])
            for k in sorted({r["kind"] for r in completed})
        },
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary["primary"], sort_keys=True))
    return (
        2
        if any(
            summary["primary"][k]
            for k in ("compile_errors", "analysis_errors", "units_with_gaps")
        )
        else 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
