# SPDX-FileCopyrightText: © 2026 EazyHood
#
# SPDX-License-Identifier: Apache-2.0

"""Compile the paired kernel fixtures with SFPI, then verify their per-thread diagnostics."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from analyze import analyze_tree
from protocol import THREADS, check_sanitizer, load_rules

HERE = Path(__file__).resolve().parent
CASES = {
    "stride": ("PACK:tilize-stride",),
    "transpose": ("UNPACK:argument-mismatch",),
    "matmul": ("UNPACK:format-mismatch", "UNPACK:format-mismatch"),
    "pack": ("PACK:format-mismatch",),
    "copy": ("UNPACK:format-mismatch",),
    "choice": ("UNPACK:format-mismatch",),
    "branch": ("UNPACK:missing-init", "MATH:missing-init"),
    "named": ("UNPACK:missing-init", "MATH:missing-init"),
    "intervening": ("UNPACK:intervening-init", "MATH:intervening-init"),
    "loop": ("UNPACK:loop-invariant-init", "MATH:loop-invariant-init"),
    "untilize": ("PACK:missing-uninit",),
    "tilize": ("UNPACK:missing-uninit",),
    "fast": ("UNPACK:missing-uninit", "MATH:missing-uninit", "PACK:missing-uninit"),
    "reduce": ("UNPACK:argument-mismatch", "MATH:argument-mismatch"),
    "late": ("PACK:late-configure", "PACK:unknown-format"),
    "bcast_route": ("UNPACK:format-mismatch",),
    "welford": ("MATH:missing-init",),
    "two_pass": ("MATH:intervening-init",),
    "fill": ("MATH:missing-init",),
    "broadcast": ("UNPACK:missing-uninit", "MATH:missing-uninit"),
    "sfpu": ("MATH:intervening-init",),
    "binary": ("MATH:intervening-init",),
    "sfpu_args": ("MATH:argument-mismatch",),
    "copy_dest": tuple(f"{t}:deprecated-api" for t in THREADS),
    "dimension": ("UNPACK:argument-mismatch",),
    "deprecated": tuple(f"{t}:deprecated-init" for t in THREADS),
    "runtime": ("UNPACK:unknown-format",),
}


def descriptor(arch, formats, fidelity=4, approx=False, fp32=False):
    """32x32 compile-only test tiles, with the same source and destination formats."""
    n = 64 if arch == "bh" else 32
    ids = [formats.get(i, 255) for i in range(n)]
    sizes = {0: 4096, 5: 2048, 6: 1088, 24: 4096}
    lines = [
        "#pragma once",
        '#include "llk_defs.h"',
        f"constexpr ckernel::MathFidelity MATH_FIDELITY = static_cast<ckernel::MathFidelity>({fidelity});",
        f"constexpr bool APPROX = {str(approx).lower()};",
        f"constexpr bool DST_ACCUM_MODE = {str(fp32).lower()};",
        "#define DST_SYNC_MODE DstSync::SyncHalf",
    ]
    arrays = dict(
        src_format=ids,
        dst_format=ids,
        tile_num_faces=[4] * n,
        partial_face=[0] * n,
        tile_face_r_dim=[16] * n,
        narrow_tile=[0] * n,
        tile_r_dim=[32] * n,
        tile_c_dim=[32] * n,
        tile_size=[sizes.get(i, 1088) for i in ids],
        num_faces_r_dim=[2] * n,
        num_faces_c_dim=[2] * n,
    )
    for direction in ["unpack", "pack"]:
        for key, values in arrays.items():
            kind = "uint16_t" if key == "tile_size" else "uint8_t"
            data = ",".join(map(str, values))
            lines.append(f"constexpr {kind} {direction}_{key}[{n}] = {{{data}}};")
    return "\n".join(lines) + "\n"


def write_inputs(group, source, desc, defines="", shim=""):
    group.mkdir(parents=True, exist_ok=False)
    (group / "chlkc_descriptors.h").write_text(desc, encoding="utf-8")
    (group / "defines_generated.h").write_text(
        "#pragma once\n#define NOC_MODE 0\n" + defines, encoding="utf-8"
    )
    for thread in THREADS:
        (group / f"chlkc_{thread.lower()}.cpp").write_text(
            f'#define TRISC_{thread}\n#include "defines_generated.h"\nvoid kernel_main();\n'
            f'#include "{source}"\n{shim}\n',
            encoding="utf-8",
        )


def flags(repo, sfpi, arch, i):
    """Use the real TRISC entry, wrappers, PCH source and LLK headers with fixed test flags."""
    family, chip = (
        ("blackhole", "blackhole") if arch == "bh" else ("wormhole", "wormhole_b0")
    )
    metal = repo / "tt_metal"
    hw = metal / "hw"
    api = hw / "ckernels" / chip / "metal"
    inc = hw / "inc/internal/tt-1xx"
    llk = metal / "tt-llk"
    arch_llk = llk / ("tt_llk_" + chip)
    fw = hw / "firmware/src/tt-1xx"
    paths = [
        ".",
        "..",
        repo,
        repo / "ttnn",
        repo / "ttnn/cpp",
        hw / "inc",
        llk / "common",
        llk / "tools/include",
        metal / "hostdevcommon/api",
        metal / "api",
        sfpi / "include",
        api / "common",
        api / "llk_io",
        inc,
        inc / family,
        inc / family / (chip + "_defines"),
        inc / family / "noc",
        arch_llk / "common/inc",
        arch_llk / "llk_lib",
        arch_llk / "llk_lib/hal",
        api / "llk_api",
        api / "llk_api/llk_sfpu",
        fw,
    ]
    common = (
        "-O3 -std=c++17 -ftt-nttp -ftt-constinit -ftt-consteval -ftt-no-dyninit "
        "-flto=1 -flto-partition=one -ffast-math -fno-finite-math-only -fsigned-zeros "
        "-fno-associative-math -fno-exceptions -fno-rtti -fno-use-cxa-atexit "
        "--param=min-pagesize=0 -DIS_NOT_POW2_NUM_L1_BANKS=1 -DTENSIX_FIRMWARE -DLOCAL_MEM_EN=0 "
        "-DDISABLE_SFPLOADMACRO -DPROGRAMMABLE_CORE_TYPE=0 -DKERNEL_BUILD -DTT_METAL_TTSIM"
    )
    device = (
        (
            "-DLOG_BASE_2_OF_NUM_DRAM_BANKS=3 -DNUM_DRAM_BANKS=8 -DNUM_L1_BANKS=120 "
            "-DPCIE_NOC_X=19 -DPCIE_NOC_Y=24 -DDISPATCH_MESSAGE_ADDR=4290184248"
        )
        if arch == "bh"
        else (
            "-DIS_NOT_POW2_NUM_DRAM_BANKS=1 -DNUM_DRAM_BANKS=12 -DNUM_L1_BANKS=72 "
            "-DPCIE_NOC_X=0 -DPCIE_NOC_Y=3 -DROUTING_FW_ENABLED -DDISPATCH_MESSAGE_ADDR=4290183304"
        )
    )
    return [
        *common.split(),
        *device.split(),
        f"-mcpu=tt-{arch}-tensix",
        f"-DARCH_{family.upper()}",
        f"-DPROCESSOR_INDEX={2+i}",
        f"-DUCK_CHLKC_{THREADS[i]}",
        f"-DCOMPILE_FOR_TRISC={i}",
        '-DFULL_KERNEL_NAME="order_cases/"',
        *(f"-I{p}" for p in paths),
        "-include",
        str(hw / "inc/internal/pch.h"),
        "-c",
        str(fw / "trisck.cc"),
        "-o",
        "trisck.o",
        "-fdump-tree-cfg-lineno-uid=sfpi.cfg",
        "-fdump-tree-original-lineno=sfpi.original",
    ]


def compile_one(job):
    group, compiler, i, args = job
    out = group / f"trisc{i}"
    out.mkdir()
    (out / "argv.json").write_text(json.dumps(args, indent=2) + "\n", encoding="utf-8")
    result = subprocess.run(
        [compiler, *args],
        cwd=out,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
    )
    (out / "compile.log").write_bytes(result.stdout)
    if result.returncode:
        return f"{out}\n{result.stdout.decode(errors='replace')[:1750]}"
    return ""


def prepare(root, repo, sfpi, compiler, selected):
    for arch in ["bh", "wh"]:
        for case in selected:
            for broken in (0, 1):
                group = root / arch / f"{case}_{broken}"
                shim = (
                    "void kernel_main() { named_copy<0>(get_arg_val<uint32_t>(0)); }"
                    if case == "named"
                    else ""
                )
                write_inputs(
                    group,
                    HERE / "order_cases.cpp",
                    descriptor(
                        arch,
                        (
                            {0: 5, 2: 6, 16: 5}
                            if case == "choice"
                            else {0: 5, 1: 6, 16: 5, 17: 6}
                        ),
                    ),
                    f"#define CASE_{case.upper()}\n#define BROKEN {broken}\n",
                    shim,
                )
                for i in range(3):
                    yield group, compiler, i, flags(repo, sfpi, arch, i)


def verify(records, selected=CASES):
    required = {
        (arch, f"{case}_{variant}", thread)
        for arch in ("bh", "wh")
        for case in selected
        for variant in (0, 1)
        for thread in THREADS
    }
    present = {(r["arch"], r["kernel"], r["thread"]) for r in records}
    if not required or required != present or len(present) != len(records):
        return [
            f"unexpected test matrix: {len(required-present)} missing, {len(present-required)} extra, {len(records)-len(present)} duplicate"
        ]
    issues = []
    for record in records:
        stem, broken = record["kernel"].rsplit("_", 1)
        thread = record["thread"]
        expected = (
            CASES[stem]
            if broken == "1"
            and (stem != "stride" or record["arch"] == "bh")
            and (stem != "dimension" or record["arch"] == "wh")
            else ()
        )
        wanted = sorted(x.split(":")[1] for x in expected if x.split(":")[0] == thread)
        items = record.get("findings", []) + record.get("unknown", [])
        actual = sorted(f["rule"] for f in items)
        for item in items:
            rule = item["rule"]
            level = (
                "unknown"
                if rule.startswith("unknown-")
                else (
                    "warning"
                    if rule
                    in {"loop-invariant-init", "deprecated-api", "late-configure"}
                    or stem == "broadcast"
                    else "error"
                )
            )
            checked_sites = [item["at"]]
            if rule not in (
                "missing-init",
                "deprecated-init",
                "deprecated-api",
                "unknown-format",
            ):
                checked_sites.append(item.get("prior", ""))
            if (
                any(
                    not re.search(r"(?:^|/)order_cases\.cpp:[1-9]\d*$", s)
                    for s in checked_sites
                )
                or item["severity"] != level
            ):
                issues.append(str(item))
        if wanted != actual or "error" in record or record.get("gaps"):
            issues.append(
                f"{record['arch']}/{record['kernel']}/{thread}: expected {wanted}, got "
                f"{actual} {record.get('gaps', [])} {record.get('error','')}"
            )
    return issues


def run(args, out):
    repo, sfpi = args.repo.resolve(), args.sfpi.resolve()
    compiler = (args.compiler or sfpi / "compiler/bin/riscv-tt-elf-g++").resolve()
    rules = load_rules()
    header = repo / "tt_metal/tt-llk/tools/include/sanitizer/operation.h"
    check_sanitizer(rules, header.read_text(encoding="utf-8"))
    then = perf_counter()
    jobs = list(prepare(out, repo, sfpi, compiler, args.only or CASES))
    with ThreadPoolExecutor(args.jobs) as pool:
        errors = [e for e in pool.map(compile_one, jobs) if e]
    after_compile = perf_counter()
    print(
        f"Compiled {len(jobs)-len(errors)}/{len(jobs)} units in {after_compile-then:.2f}s",
        flush=True,
    )
    if errors:
        print("\n".join(errors[:3]), file=sys.stderr)
        return 1
    records = analyze_tree(out, rules)
    problems = verify(records, args.only or CASES)
    seconds = perf_counter() - after_compile
    report = {
        "units": records,
        "problems": problems,
        "compile_seconds": round(after_compile - then, 4),
        "analysis_seconds": round(seconds, 4),
    }
    (out / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Analyzed {len(records)} units in {seconds:.2f}s, {len(problems)} expectation failures"
    )
    for p in problems:
        print(p, file=sys.stderr)
    return int(bool(problems))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=HERE / "../../../..")
    ap.add_argument("--sfpi", type=Path, required=True)
    ap.add_argument("--compiler", type=Path, help="override the local SFPI C++ driver")
    ap.add_argument("--out", type=Path, help="retain all files under a new directory")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--only", nargs="+", choices=CASES)
    args = ap.parse_args()
    if args.out:
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=False)
        return run(args, out)
    with tempfile.TemporaryDirectory() as temp:
        return run(args, Path(temp))


if __name__ == "__main__":
    sys.exit(main())
