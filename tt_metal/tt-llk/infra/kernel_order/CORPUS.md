# Compute API ordering on Wormhole and Blackhole

[Reproduction instructions](README.md#reproduce-the-reviewed-corpus) · [Decision ledger](triage.csv) · [Review notes](decisions.json)

The offline run compiled **6,365 of 6,777 primary translation units** with SFPI 8.7.0. Of those, 5,595 exposed modeled LLK or API events. 770 compiled with no tracked event. All 875 diagnostics have a decision. **Coverage is incomplete.** 412 target builds failed. None was treated as a clean kernel.

This report describes a draft against [`0549c48ff32a`](https://github.com/tenstorrent/tt-metal/tree/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9). The wall time was **3,526.48 seconds** on Linux under Docker with Python 3.12 and four workers, including compilation, analysis and the 54 control units. The run used no saved CFGs and shared its host with other jobs. Timing excludes input collection, manual review and the separate regression suite.

## Inputs and coverage

A source is a kernel file or an embedded source at a particular anchor. The 935 primary sources span 918 paths. A configuration selects one target and one set of headers, compiler flags and specialization arguments. Each configuration contributes three translation units, one per TRISC. A source can have multiple configurations. Source counts across kinds and targets can overlap.

| Group | Sources | Configs | Units | Compiled | Failed | With events | With unknowns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| models/ | 213 | 430 | 1,290 | 1,126 | 164 | 1,021 | 162 |
| tests/ | 254 | 542 | 1,626 | 1,407 | 219 | 831 | 59 |
| tt-train/ | 33 | 82 | 246 | 243 | 3 | 241 | 29 |
| ttnn/ | 435 | 1,205 | 3,615 | 3,589 | 26 | 3,502 | 460 |
| **Total** | 935 | 2,259 | 6,777 | 6,365 | 412 | 5,595 | 710 |

| Group | Sources | Configs | Units | Compiled | Failed | With events | With unknowns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blackhole | 935 | 1,140 | 3,420 | 3,391 | 29 | 2,974 | 391 |
| Wormhole | 935 | 1,119 | 3,357 | 2,974 | 383 | 2,621 | 319 |
| Factory JIT | 100 | 528 | 1,584 | 1,584 | 0 | 1,584 | 181 |
| Reconstructed JIT | 5 | 27 | 81 | 81 | 0 | 81 | 4 |
| Static profile | 809 | 1,640 | 4,920 | 4,556 | 364 | 3,901 | 522 |
| Embedded source | 32 | 64 | 192 | 144 | 48 | 29 | 3 |

- **Factory JIT** uses generated inputs from TTNN program factories with mock UMD devices. The inputs come from 100 paths. No kernel ran on hardware.
- **Reconstructed JIT** uses the repository JIT with program descriptors built separately from the source and launchers. This includes the training SDPA backward kernel and selected test cases. These configurations do not attest to a factory invocation.
- **Static profiles** use test descriptors, selected defines and explicit compile arguments. Defaults can force a branch that a product launcher never selects. A default argument is only evidence about the translation unit that contains it. Debug cases include 36 profiles with `DEBUG_PRINT_ENABLED`.
- **Embedded sources** preserve 32 literal bodies from host files with a stable source anchor. They use the test build environment.
- The separate controls cover 33 intended compiler rejections, three WH failures before the intended rejection, 12 builds with supplemental includes and six builds from a disabled debug test. They contribute no primary findings.

The starting inventory covered 21,298 files under the four roots, including C++, headers, Python, build files and test scripts. A prefilter retained 3,868 paths. Entry and API indicators, locations, host references and test fixtures narrowed it to 903 standalone files. The scan included singular `kernel/` directories and TRISC test entry points without compute operations. A separate pass examined 216 string candidates. It excluded 18 fragments requiring dynamic assembly and one negative control, among other host and dataflow strings. Three ambiguous files lacked a confirmed compute launch. This is a frozen input inventory. Future generated kernels, all possible arguments and every host-reachable path are outside this measurement.

## Findings

A row is one emitted diagnostic for one configuration and thread. A recurrent line can have multiple reports. There are 176 distinct reported source locations and 191 distinct rule/location pairs. The ledger joins every row by configuration ID, thread and a digest of its identity, rule, severity, location, prior site and message. [`review.py`](review.py) expands the 106 shared notes into one CSV row per finding and rejects a changed or missing row.

| Rule | Severity | Reports | TP | FP | FP / reports |
| --- | --- | ---: | ---: | ---: | ---: |
| `missing-init` | error | 43 | 2 | 41 | 95.35% |
| `intervening-init` | error | 221 | 0 | 221 | 100.00% |
| `argument-mismatch` | error | 40 | 6 | 34 | 85.00% |
| `missing-uninit` | error | 32 | 32 | 0 | 0.00% |
| `missing-uninit` | warning | 315 | 0 | 315 | 100.00% |
| `deprecated-init` | error | 0 | 0 | 0 | — |
| `format-mismatch` | error | 18 | 0 | 18 | 100.00% |
| `tilize-stride` | error | 0 | 0 | 0 | — |
| `loop-invariant-init` | warning | 179 | 149 | 30 | 16.76% |
| `deprecated-api` | warning | 23 | 23 | 0 | 0.00% |
| `late-configure` | warning | 4 | 4 | 0 | 0.00% |
| **Errors** |  | 354 | 40 | 314 | 88.70% |
| **Warnings** |  | 521 | 176 | 345 | 66.22% |
| **Total** |  | 875 | 216 | 659 | 75.31% |

TP means the call sequence or stated advisory condition is supported for the compiled profile under the proposed rule. It is **not a count of faulty models**. FP includes infeasible paths, unsupported correlations, no-op cleanup and unresolved cases charged against the checker. A dash means no reports. FP / reports is the fraction of reported findings rejected, `FP / (TP + FP)`. No true-negative oracle exists for this run, so it does not estimate `FP / (FP + TN)` or recall.

| Evidence | Reports | TP | FP | FP / reports |
| --- | ---: | ---: | ---: | ---: |
| `advisory` | 27 | 27 | 0 | 0.00% |
| `conservative` | 24 | 0 | 24 | 100.00% |
| `correlation` | 253 | 0 | 253 | 100.00% |
| `exit-policy` | 29 | 29 | 0 | 0.00% |
| `fixture-init` | 2 | 2 | 0 | 0.00% |
| `fixture-transition` | 3 | 3 | 0 | 0.00% |
| `infeasible` | 67 | 0 | 67 | 100.00% |
| `loop` | 69 | 69 | 0 | 0.00% |
| `loop-conditional` | 80 | 80 | 0 | 0.00% |
| `no-op` | 315 | 0 | 315 | 100.00% |
| `parameter` | 6 | 6 | 0 | 0.00% |

The separation matters for review.

- 6 reports identify different arguments at init and execution. In `pack_block_2_0.cpp` (38, 46) and `reconfig_srca_2_0.cpp` (32, 40), the explicit descriptor init defaults `UnpackToDest` to false and the legacy copy selects true. In `engine_norm_projection_compute.cpp` (66, 68–69) the setup uses column broadcast while the copies request none. The sequence may be deliberate.
- 29 reports identify outstanding teardown at kernel exit. The documentation in `api/compute/tilize.h` and `api/compute/pack_untilize.h` describes switching to another operation. LLK review is needed on final exit. 5 additional reports concern deliberate sentinel transitions or a compile-only SDPA fixture.
- 27 reports flag legacy execution calls or late first hardware configuration. A deprecated execution API is counted separately from a deprecated initializer.
- 69 reports have evidence for repeated setup in a fixed profile. 80 reports concern invariant setup on a compiled back edge where a repeat depends on runtime bounds. Neither classification proves that moving the call is safe.
- 315 reports concern unary broadcast cleanup. The WH and BH bodies in `llk_unpack_A.h` and `llk_math_eltwise_unary_datacopy.h` are empty. The pairing convention is advisory. These rows count as FP for a mandatory cleanup check.
- 160 rejected rows come from `sparse_ring_streaming.hpp` and its helpers. For example, the max reduction initializes its width sentinel to zero at line 697. A positive width forces setup at lines 722–727 before execution at 730. Treating the two conditions independently admits a spurious path. Other rejected paths and uncertainties are recorded by site.

### Source locations for follow-up

The 18 rows below group the 40 supported error reports by review decision, rule, thread and pair of locations. This is the list to check before filing or fixing anything. The expanded CSV includes every advisory and every rejected diagnostic as well.

| Basis | Prior site | Reported site | Thread | Target | Reports |
| --- | --- | --- | --- | --- | ---: |
| `parameter` | [`pack_block_2_0.cpp:38`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/tests/tt_metal/tt_metal/test_kernels/compute/pack_block_2_0.cpp#L38) | [`pack_block_2_0.cpp:46`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/tests/tt_metal/tt_metal/test_kernels/compute/pack_block_2_0.cpp#L46) | UNPACK | BH | 1 |
| `parameter` | [`reconfig_srca_2_0.cpp:32`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/tests/tt_metal/tt_metal/test_kernels/compute/reconfig_srca_2_0.cpp#L32) | [`reconfig_srca_2_0.cpp:40`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/tests/tt_metal/tt_metal/test_kernels/compute/reconfig_srca_2_0.cpp#L40) | UNPACK | BH | 1 |
| `parameter` | [`engine_norm_projection_compute.cpp:66`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/engine_norm_projection_compute.cpp#L66) | [`engine_norm_projection_compute.cpp:68`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/engine_norm_projection_compute.cpp#L68) | UNPACK | BH, WH | 2 |
| `parameter` | [`engine_norm_projection_compute.cpp:66`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/engine_norm_projection_compute.cpp#L66) | [`engine_norm_projection_compute.cpp:69`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/engine_norm_projection_compute.cpp#L69) | UNPACK | BH, WH | 2 |
| `fixture-init` | — | [`sdpa_chunk_compile_limits.cpp:32`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/tests/tt_metal/tt_metal/test_kernels/compute/sdpa_chunk_compile_limits.cpp#L32) | PACK | BH | 2 |
| `fixture-transition` | [`compute_kernel_sentinel.cpp:90`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/tests/tt_metal/tt_metal/test_kernels/compute/compute_kernel_sentinel.cpp#L90) | [`compute_kernel_sentinel.cpp:100`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/tests/tt_metal/tt_metal/test_kernels/compute/compute_kernel_sentinel.cpp#L100) | PACK | BH, WH | 2 |
| `fixture-transition` | [`compute_kernel_sentinel.cpp:100`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/tests/tt_metal/tt_metal/test_kernels/compute/compute_kernel_sentinel.cpp#L100) | [`compute_kernel_sentinel.cpp:103`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/tests/tt_metal/tt_metal/test_kernels/compute/compute_kernel_sentinel.cpp#L103) | UNPACK | WH | 1 |
| `exit-policy` | [`bilinear.cpp:99`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/ttnn/cpp/ttnn/operations/pool/upsample/device/kernels/compute/bilinear.cpp#L99) | [`bilinear.cpp:111`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/ttnn/cpp/ttnn/operations/pool/upsample/device/kernels/compute/bilinear.cpp#L111) | PACK | BH, WH | 2 |
| `exit-policy` | [`bilinear.cpp:98`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/ttnn/cpp/ttnn/operations/pool/upsample/device/kernels/compute/bilinear.cpp#L98) | [`bilinear.cpp:111`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/ttnn/cpp/ttnn/operations/pool/upsample/device/kernels/compute/bilinear.cpp#L111) | UNPACK | BH, WH | 2 |
| `exit-policy` | [`down_compute.cpp:98`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert/device/kernels/down_compute.cpp#L98) | [`down_compute.cpp:251`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert/device/kernels/down_compute.cpp#L251) | PACK | BH, WH | 2 |
| `exit-policy` | [`compute_pool_2d.cpp:115`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/ttnn/cpp/ttnn/operations/pool/generic/device/kernels/compute/compute_pool_2d.cpp#L115) | [`compute_pool_2d.cpp:265`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/ttnn/cpp/ttnn/operations/pool/generic/device/kernels/compute/compute_pool_2d.cpp#L265) | PACK | BH, WH | 4 |
| `exit-policy` | [`compute_pool_2d.cpp:113`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/ttnn/cpp/ttnn/operations/pool/generic/device/kernels/compute/compute_pool_2d.cpp#L113) | [`compute_pool_2d.cpp:265`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/ttnn/cpp/ttnn/operations/pool/generic/device/kernels/compute/compute_pool_2d.cpp#L265) | UNPACK | BH, WH | 4 |
| `exit-policy` | [`compute_kernel_sentinel.cpp:134`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/tests/tt_metal/tt_metal/test_kernels/compute/compute_kernel_sentinel.cpp#L134) | [`compute_kernel_sentinel.cpp:136`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/tests/tt_metal/tt_metal/test_kernels/compute/compute_kernel_sentinel.cpp#L136) | UNPACK | BH, WH | 2 |
| `exit-policy` | [`unpack_tilizeA_B.cpp:14`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/tests/tt_metal/tt_metal/test_kernels/compute/unpack_tilizeA_B.cpp#L14) | [`unpack_tilizeA_B.cpp:60`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/tests/tt_metal/tt_metal/test_kernels/compute/unpack_tilizeA_B.cpp#L60) | UNPACK | BH, WH | 2 |
| `exit-policy` | [`tilize_8x32_kernel.cpp:18`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/models/demos/deepseek_v3_b1/micro_ops/tilize_8x32/kernels/tilize_8x32_kernel.cpp#L18) | [`tilize_8x32_kernel.cpp:23`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/models/demos/deepseek_v3_b1/micro_ops/tilize_8x32/kernels/tilize_8x32_kernel.cpp#L23) | UNPACK | BH, WH | 4 |
| `exit-policy` | [`compute.cpp:548`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/ttnn/cpp/ttnn/operations/experimental/topk_large_indices/device/kernels/compute.cpp#L548) | [`compute.cpp:935`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/ttnn/cpp/ttnn/operations/experimental/topk_large_indices/device/kernels/compute.cpp#L935) | PACK | BH | 3 |
| `exit-policy` | [`compute_topk_rows.cpp:270`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/models/demos/glm53_flash/custom_ops/topk_rows/kernels/compute_topk_rows.cpp#L270) | [`compute_topk_rows.cpp:319`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/models/demos/glm53_flash/custom_ops/topk_rows/kernels/compute_topk_rows.cpp#L319) | PACK | BH | 3 |
| `exit-policy` | [`compute_topk_rows_seg.cpp:295`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/models/demos/glm53_flash/custom_ops/topk_rows/kernels/compute_topk_rows_seg.cpp#L295) | [`compute_topk_rows_seg.cpp:357`](https://github.com/tenstorrent/tt-metal/blob/0549c48ff32a2e68c910e0b2fbedb7e4e9c834c9/models/demos/glm53_flash/custom_ops/topk_rows/kernels/compute_topk_rows_seg.cpp#L357) | PACK | BH | 1 |

### Incomplete or uncertain analysis

At least one configuration compiled all three threads on both targets for **788** sources, on one target for **136** and on neither target for **11**. There were no analyzer exceptions or reported structural gaps on successful units. This is a control-flow check with a finite rule table. It cannot certify every instruction or every feasible path.

There are 2,592 separate unknown records across 710 units. They are outside the TP/FP denominator. 9 units used modeled external reads and 175 used explicit callback contracts. The raw unit file records which ones.

| Unknown | Records |
| --- | ---: |
| `unknown-argument` | 486 |
| `unknown-format` | 1,568 |
| `unknown-sfpu` | 531 |
| `unknown-stride` | 7 |

Of 412 failed target builds, 383 were WH and 29 BH. 108 failed on `data_format_derive.h`, which was available only in the BH include tree. A failure of a selected profile does not establish that the source is unsupported on that architecture. The following entries had no complete three-thread build on either target. `units.jsonl` retains the individual compiler diagnostics.

| Source or literal | Affected threads | First obstacle |
| --- | --- | --- |
| `models/autoports/zai_org_glm_5_3_flash/tt/kernels/mhc_post_pf7a/compute.cpp` | MATH | The MATH branch uses an undeclared `lltt`. |
| `tests/tt_metal/tt_metal/test_kernels/compute/3T/matmul_large_block_zm/zm_3m_math.cpp` | All | The selected `llk_math_matmul_init` signature does not resolve. |
| `tests/tt_metal/tt_metal/test_kernels/compute/3T/matmul_large_block_zm/zm_3m_pack.cpp` | All | The `llk_wait_for_free_tiles` declaration is missing. |
| `tests/tt_metal/tt_metal/test_kernels/compute/dfb_intra_and_consume_all.cpp` | UNPACK | UNPACK cannot resolve `CSR::TRISC_ID`. |
| `tests/tt_metal/tt_metal/test_kernels/compute/eltwise_copy_block.cpp` | All | Missing `copy_tile` declaration. |
| `tests/tt_metal/tt_metal/test_kernels/compute/eltwise_sfpi.cpp` | All | Missing `CBIndex` declaration. |
| `ttnn/cpp/ttnn/kernel/compute/bmm_tilize_untilize.cpp` | All | The four-argument reconfiguration call fails. PACK also has a syntax error. |
| `models/demos/glm53_flash/custom_ops/paged_sparse_sdpa/kernels/compute_paged_sparse_sdpa.cpp` | All | The host tile constants header rejects kernel compilation. |
| `tests/tt_metal/tt_metal/dispatch/dispatch_program/test_dispatch_program_with_kernel_created_from_string.cpp:52` | All | The embedded C++ literal has an unmatched brace. |
| `tests/tt_metal/tt_metal/test_kernels/misc/watcher_asserts.cpp` | All | The TRISC build excludes the signal helper. |
| `tests/tt_metal/tt_metal/test_kernels/device_print/print_user_global_names.cpp` | All | `union F32` conflicts with the debug print struct. |

## Before enabling the check

The rule table and the lightweight workflow step need LLK review. In particular, agree on the two cleanup policies and inspect the argument differences with their owners. The report is a review queue. It does not claim that follow-up fixes have landed or that issues have been filed. The proposed CI job runs paired fixtures only. The offline corpus replay runs separately.
