# LLK compute API ordering checker

This advisory checker reads the control flow emitted by SFPI for each TRISC. It runs on a CPU. Each invocation checks the paths and specializations present in the supplied builds. Use a separate build directory for each combination of source, descriptors, compile-time arguments and defines.

## Try it from the repository root

Python 3.10 or later suffices for the analyzer and unit tests. The compiler tests use the repository SFPI installation on Linux. The following commands assume SFPI has already been installed under `tt_metal/tt-llk/tests/sfpi` by `tests/install_sfpi.sh` in the LLK tree.

```sh
tool=tt_metal/tt-llk/infra/kernel_order
header=tt_metal/tt-llk/tools/include/sanitizer/operation.h
python3 -B "$tool/test_order.py"
python3 -B "$tool/analyze.py" --sanitizer "$header"
python3 -B "$tool/run_kernels.py" --sfpi tt_metal/tt-llk/tests/sfpi --out /tmp/order-cases
python3 -B "$tool/analyze.py" /tmp/order-cases --sanitizer "$header" --json /tmp/order-report.json
```

Choose a fresh `--out` directory. Omit it to use a temporary directory. For the five historical pairs alone, add `--only stride transpose matmul pack copy` to `run_kernels.py`. Use `--jobs` to limit parallel compiler processes. The fixtures deliberately include invalid call sequences. Never run these kernels on a device.

The compiler test driver builds two variants of each case on Wormhole and Blackhole, each with UNPACK, MATH and PACK. It uses the real TRISC firmware source, LLK and compute API headers, with fixed test descriptors and generated wrappers. It checks the exact matrix, per-thread rules, severities and locations. `CASE_NAMED` uses a small explicit shim following the generated `TT_KERNEL` calling convention. `CASE_DEPRECATED` defines a removed spelling only inside the fixture. `CASE_RUNTIME` expects an unknown operand. The driver returns a failure for a regression. The proposed LLK hardware-free workflow step is advisory.

| Case | Reproduced ordering | Expected affected path |
| --- | --- | --- |
| [#61146](https://github.com/tenstorrent/tt-metal/issues/61146) | Packer reconfigured after tilize init | PACK on Blackhole for the 32-wide BF16 fixture |
| [#59276](https://github.com/tenstorrent/tt-metal/issues/59276) | Different values of `AccumulateToDest` | UNPACK |
| [#39199](https://github.com/tenstorrent/tt-metal/issues/39199) | Matmul operands reconfigured in forward order | UNPACK, one diagnostic per input |
| [#41012](https://github.com/tenstorrent/tt-metal/issues/41012) | Output format changes without a pack reconfiguration | PACK |
| [#41015](https://github.com/tenstorrent/tt-metal/issues/41015) | New input format installed after copy init | UNPACK |

## Review plan

A useful first review is to trace one fixture across three files. Start with the transpose pair in [order_cases.cpp](order_cases.cpp), check the thread and expected diagnostic in [run_kernels.py](run_kernels.py), then compare the init and execution bindings in [rules.json](rules.json) against the sanitizer. A known disagreement should name both calls on UNPACK. The corrected case should produce no such error. Then inspect the separate `runtime` pair for an unresolved operand. It should be recorded as unknown.

Use the unit tests to exercise joins, loop revisits, argument resolution and schema drift. Use the paired builds for the actual compiler expansion. The offline sweep below checks a fixed distribution of builds. Keep its ledger separate from the analyzer. The analyzer never consults verdicts when deciding whether to emit a finding. To test workflow selection, run `python3 -m pytest --noconftest .github/scripts/utils/test_find_changed_files.py` from the repository root with pytest installed.

## Reproduce the reviewed corpus

Read the [coverage report](CORPUS.md) for the pinned checkout, the compiler build and the expected gaps. The snapshot is compressed JSON containing build inputs, including C++ and compiler arguments. Inspect changes before running them. Run this command offline in a trusted Linux checkout with the patch applied. It is separate from CI. Choose a new output path.

```sh
out=/tmp/order-corpus
rc=0
python3 -B "$tool/corpus.py" --sfpi tt_metal/tt-llk/tests/sfpi --out "$out" --jobs 4 || rc=$?
printf 'corpus exit %s\n' "$rc"
test -s "$out/summary.json" && python3 -B "$tool/review.py" "$out" --csv "$out/review.csv"
```

The build data comes from the pinned checkout, the [matching TTNN build](https://github.com/tenstorrent/tt-metal/actions/runs/52052115333/artifacts/17953182028) with mock UMD devices for the JIT inputs, and separate test profiles. Replaying the snapshot needs [SFPI 8.7.0](https://github.com/tenstorrent/sfpi/releases/tag/8.7.0) and the checkout. It does not fetch a wheel or contact the devices.

To inspect the input without running a compiler, use `gzip -dc "$tool/corpus.json.gz" | python3 -m json.tool | less`. Each configuration references a flag vector and a map of generated files by key. The file text is in `blobs`. The materializer substitutes local source and repository paths. It expands each flag vector once per thread. The runner verifies the compressed snapshot, the compiler driver and the listed source files. Imported headers and the other compiler components still depend on the checkout and toolchain. Use the recorded revision for comparisons.

The pinned run exits with status 2 because some target profiles fail to compile. Keep those failures in the denominator for coverage. The review command requires an unfiltered run. It checks identities, per-kind counts, event sites, unknowns, controls and every decision against the reviewed snapshot. A successful match reproduces the reported limitations. Inspect the compiler messages in `units.jsonl` separately. A review fingerprint checks which units failed, independent of compiler wording.

For smaller runs, select a subset with `--kind factory`, `--arch bh` or `--source <substring>`. Add `--cache` to retain the compressed analyzer inputs or the compiler log on failure. A filter that selects nothing is an error.

## Analyze an existing kernel build

Use a trusted, local SFPI build. Keep the generated headers, compiler flags, thread wrapper, entry shim, target architecture and working directory for each translation unit. Add `-fdump-tree-cfg-lineno-uid=sfpi.cfg -fdump-tree-original-lineno=sfpi.original -save-temps=obj` to each TRISC compile with its own output directory. This asks the compiler for the CFG before inlining. A compile database alone is insufficient if the generated headers have been discarded. Use `-o trisck.o` and keep both dumps and `trisck.ii` from the same invocation. The preprocessed text supplies startup flags and context for certain debug calls. Keep the line markers. For a named dataflow buffer, the original tree may retain a literal ID that the CFG replaced with a constant pool label. The analyzer matches the source location, constructor, object and temporary across both dumps. It leaves missing or ambiguous IDs unknown. Never mix captures or reuse stale dump directories. The analyzer never executes captured commands.

Collect the outputs under this layout. Use `wh` for Wormhole and `bh` for Blackhole.

```text
captures/
  bh/
    <configuration-id>/
      chlkc_descriptors.h
      trisc0/{sfpi.cfg,sfpi.original,trisck.ii}
      trisc1/{sfpi.cfg,sfpi.original,trisck.ii}
      trisc2/{sfpi.cfg,sfpi.original,trisck.ii}
```

Optionally put a JSON string array `argv.json` beside each CFG with the original compiler arguments. If present, the analyzer checks the architecture and TRISC flags against their path. Without it, the directory names supply that information. Keep an external inventory of expected configuration IDs. A wholly omitted directory cannot be discovered from the remaining files.

```sh
python3 -B "$tool/analyze.py" captures --sanitizer "$header" --json report.json
```

The report separates diagnostics, unknown values, analysis gaps and failed translation units. The command exits with status 2 for incomplete units or gaps. Findings and unknowns are advisory. A configuration with no modeled calls offers no evidence about ordering. A clean sample does not establish a corpus-wide false-positive rate.

## How the analysis works

`sfpi_cfg.py` reads the textual GCC tree dump, including source locations, loops and successor lists. `analyze.py` starts at the compiled `kernel_main`, including the wrapper generated for named arguments. It follows helpers and specializations, carries distinct reaching machine configurations across joins and widens changing scalar values on revisits. Unknown conditions explore both successors. A loop warning requires an unchanged configuration on a mandatory path to a back edge. The checker can track a few small bounds, but a feasible second iteration may still depend on runtime data. Conditional helpers, reconfiguration, mismatched states and unknown init arguments inhibit that warning.

`protocol.py` applies `rules.json`. Each init supersedes the current operation in the same slot. FPU and SFPU have distinct slots on MATH. A matching reset ends the current operation and may restore another one. Format state is independent of the operation slot. The checker compares known source and destination formats, including reversed inputs for matmul. The stride rule depends on architecture, format and tile width. The broadcast reset is advisory pending LLK review. Experimental Blackhole fast tilize hooks explicitly report unsupported sanitizer operations, so those three rows check the lifecycle only.

| Diagnostic | Meaning |
| --- | --- |
| `missing-init` | A path to an operation lacks its required init. |
| `intervening-init` | A different operation is active in this slot. |
| `argument-mismatch` | Known contract arguments disagree. |
| `missing-uninit` | A curated teardown is outstanding at a conflicting init or exit. |
| `deprecated-init` | A call uses a recorded deprecated init spelling. |
| `deprecated-api` | The old two-argument, non-template `copy_dest_values` call is still in use. This is an execution API. |
| `late-configure` | An operation init precedes the first hardware configuration in its slot. Review the low-level sequence. |
| `loop-invariant-init` | A loop appears to repeat an unchanged init. Review before moving it. |
| `format-mismatch` | The selected CB and configured formats differ. |
| `tilize-stride` | A pack reconfiguration reset an active Blackhole tilize stride. |

`at` is the source site, and `prior` names the conflicting earlier site when one exists. API internals are attributed to the calling kernel or helper. The stride message also names the intervening reconfiguration.

## Add a rule

1. Identify the LLK entry points in `tt_metal/hw/ckernels/{blackhole,wormhole_b0}/metal/llk_api/`. Cite the header relative to that directory or use a repository path or issue URL. Record the thread, slot, init, execute calls, reset policy and architecture restrictions.
2. Map the corresponding `operation.h` struct. In `match` each field maps to an init binding, an execute binding and optionally a default for **omitted** parameters. `t0` is the first template argument and `a0` the first call argument. A present runtime operand stays unknown. List any remaining operation fields in `unchecked_fields`. The consistency check compares operation names, execution units, hoistability and the full field inventory. Review binding semantics against both API implementations.
3. Put format changes in `state_updates`. Keep changes to the interpreter limited to semantics the existing table cannot express. Record a policy for any new unsupported sanitizer entry.
4. Add positive and negative kernel variants to `order_cases.cpp`, their expected thread diagnostics to `CASES` in `run_kernels.py`, and targeted unit tests. Repeat the commands above on both architectures.

## Review boundaries

Tested with SFPI 8.7.0. GCC dump syntax can change. Indirect calls, missing bodies, ambiguous overloads, recursion and exhausted state budgets may leave units incomplete. The scalar evaluator supports a limited set of expressions. The checker is path-sensitive for modeled state, with conservative branch joins and no general alias or feasibility solver. The SFPU table covers selected targets and treats unresolved selectors as unknown. A named callback is resolved only for a unique emitted specialization. The table lists unchecked sanitizer fields explicitly. Historical deprecation rows refer to versions of `.github/deprecations.json` that recorded the removed names.

The [snapshot](CORPUS.md) spans the four requested roots on Wormhole and Blackhole. It includes explicit initialization in descriptor-based kernels. NoC, Quasar and operations that manage their state entirely inside a folded API are outside the rule model. The inventory records static profiles and generated inputs separately. It cannot enumerate every host launch or runtime path. Maintainers still need to review the rule semantics, the placement of the advisory step and which sites warrant changes.
