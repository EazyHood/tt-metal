# SPDX-FileCopyrightText: © 2026 EazyHood
#
# SPDX-License-Identifier: Apache-2.0

"""Unit checks for the dataflow engine. Run run_kernels.py for the SFPI compiler tests."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import review
from analyze import analyze_text, analyze_tree, source_site, value
from protocol import THREADS, check_sanitizer, load_rules
from run_kernels import verify
from sfpi_cfg import LOC, parse_statement, split_args

RULES = load_rules()
UCFG = "llk_unpack_hw_configure (0, 1)"
UINIT = "llk_unpack_A_init<NONE, false> (0, 0, 0)"
UCALL = "llk_unpack_A<NONE, false> (0, 0)"
MATH = "llk_math_matmul_init<HiFi4> (0, 1, 0, 1, 2)"
MULT = "llk_math_matmul<HiFi4> (0, 1, 2)"
ARR = {
    "unpack_src_format": (5, 6, 5),
    "unpack_dst_format": (5, 6, 5),
    "unpack_tile_face_r_dim": (16, 16, 16),
    "unpack_tile_num_faces": (4, 4, 4),
    "pack_src_format": (5, 6, 5),
    "pack_dst_format": (5, 6, 5),
    "pack_tile_c_dim": (32, 32, 32),
}


def graph(name, edges, chunks, loop="", params=""):
    succ = "\n".join(f";; {n} succs {{ {targets} }}" for n, targets in edges.items())
    blocks = "\n".join(f"  <bb {n}> :\n{text}" for n, text in chunks.items())
    return f";; Function {name} (_Z, funcdef_no=1)\n{loop}{succ}\nvoid {name} ({params})\n{{\n{blocks}\n}}\n\n"


def simple(*calls, name="kernel_main", params=""):
    body = "\n".join(
        f"  [probe.cpp:{line}:4] {call};"
        for line, call in enumerate((*calls, "return"), 11)
    )
    return graph(name, {2: "1"}, {2: body}, params=params)


def analyze(dump, thread="MATH", arch="bh", arrays=ARR):
    return analyze_text(dump, RULES, arch, thread, arrays)


def names(result):
    return sorted(item["rule"] for item in result["findings"])


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.config = dict(
            id="0123456789abcdef",
            arch="bh",
            path="x.cpp",
            index=17,
            kind="factory",
            variant="one",
        )
        self.units = [
            dict(
                self.config,
                thread=t,
                calls=[],
                gaps=[],
                unknown=[],
                findings=[],
                event_sites=0,
            )
            for t in THREADS
        ]
        self.finding = dict(
            at="x.cpp:3",
            prior="x.cpp:1",
            rule="missing-uninit",
            message="open",
            severity="error",
        )
        self.units[0]["findings"].append(self.finding)
        self.ledger = [
            dict(
                id=self.config["id"],
                thread=THREADS[0],
                sha256=review.fingerprint(self.units[0], self.finding),
                verdict="TP",
                note="pair",
            )
        ]
        self.notes = {"pair": dict(verdict="TP", basis="pair", reason="no reset")}

    def index(self):
        return review.index_units([self.config], self.units)

    def test_join(self):
        rows = review.join(self.index(), self.ledger, self.notes)
        self.assertEqual(review.rates(rows), {"TP": 1, "FP": 0, "FP_over_reports": 0})
        self.assertEqual(review.rates([])["FP_over_reports"], None)
        before = review.coverage_digest(self.index())
        self.units[2]["compile_s"] = 55
        self.assertEqual(before, review.coverage_digest(self.index()))
        self.units[1]["unknown"].append(dict(self.finding, severity="unknown"))
        self.assertNotEqual(before, review.coverage_digest(self.index()))

    def test_evidence_changes_even_when_the_event_count_matches(self):
        row = self.units[0]
        row.update(event_sites=1, calls=[dict(at="x.cpp:1", llk="llk_unpack_A")])
        before = review.coverage_digest(self.index())
        row["calls"][0]["at"] = "x.cpp:2"
        self.assertNotEqual(before, review.coverage_digest(self.index()))
        row["calls"][0]["at"] = "x.cpp:1"
        row["external_reads"] = ["x.cpp:2: selected"]
        self.assertNotEqual(before, review.coverage_digest(self.index()))

    def test_missing_duplicate_and_replaced_unit(self):
        for bad in (
            self.units[:2],
            self.units + [self.units[0]],
            self.units[1:] + [dict(self.units[0], arch="wh")],
        ):
            with self.assertRaises(ValueError):
                review.index_units([self.config], bad)
        for patch in (
            dict(gaps=["unresolved"]),
            dict(analysis_error="failed"),
            dict(compile_error="failed"),
        ):
            with self.assertRaises(ValueError):
                review.index_units(
                    [self.config], [dict(self.units[0], **patch), *self.units[1:]]
                )

    def test_stale_decision(self):
        for field in review.DIAGNOSTIC:
            self.units[0]["findings"] = [dict(self.finding, **{field: "changed"})]
            with self.assertRaises(ValueError):
                review.join(self.index(), self.ledger, self.notes)
        self.units[0]["findings"] = [self.finding]
        for bad in (
            [],
            self.ledger + self.ledger,
            [dict(self.ledger[0], verdict="FP")],
            [dict(self.ledger[0], note="missing")],
        ):
            with self.assertRaises(ValueError):
                review.join(self.index(), bad, self.notes)
        self.units[0]["findings"] *= 2
        with self.assertRaises(ValueError):
            review.join(self.index(), self.ledger, self.notes)

    def test_controls_cannot_match_reviews(self):
        self.config["kind"] = "negative"
        for r in self.units:
            r["kind"] = "negative"
        self.assertEqual(review.join(self.index(), [], {}), [])
        with self.assertRaises(ValueError):
            review.join(self.index(), self.ledger, self.notes)


class Order(unittest.TestCase):
    def test_aggregate_literals_require_complete_identity(self):
        from sfpi_cfg import binding_ids

        tag = "[tests/chain.cpp:38:2] "
        bind = tag + "step (TARGET_EXPR <D.72, {.Wt=1, .Ht=2}>)"
        key = ("tests/chain.cpp:38", "D.72")
        self.assertEqual(dict(binding_ids(bind)[key]), {"Wt": 1, "Ht": 2})
        self.assertNotIn(key, binding_ids(bind.replace("Ht=2", "Ht=runtime")))
        self.assertNotIn(key, binding_ids(bind.replace("D.72", "D.73")))
        self.assertNotIn(key, binding_ids(bind.replace(":38:", ":39:")))
        self.assertIsNone(binding_ids(bind + "\n" + bind)[key])
        self.assertIsNone(binding_ids(bind.replace(".Ht=", ".Wt="))[key])
        self.assertEqual(
            binding_ids(tag + "const struct T obj = {.rows=1};")[key[0], "obj"],
            (("rows", 1),),
        )

    def test_unsigned_width_is_typed(self):
        self.assertEqual(value("Wt + 4294967295", {"Wt": 2}, {"Wt"}), 1)
        self.assertEqual(value("Wt + 4294967295", {"Wt": 0}, {"Wt"}), 4294967295)
        self.assertIsNone(value("Wt + 4294967295", {"Wt": 2}))
        self.assertIsNone(value("Wt + 4294967295", {}, {"Wt"}))
        self.assertEqual(value("MIN_EXPR <a, 8>", {"a": 3}), 3)
        self.assertEqual(value("MAX_EXPR <a, 8>", {"a": 3}), 8)
        self.assertIsNone(value("MIN_EXPR <a, 8>", {}))

    def test_unsigned_width_bounds_loop(self):
        code = graph(
            "kernel_main",
            {2: "3", 3: "4 5", 4: "3", 5: "1"},
            {
                2: "  Wt = 2;\n  i = 0;",
                3: "  _3 = Wt + 4294967295;\n  if (i < _3)\n    goto <bb 4>;\n  else\n    goto <bb 5>;",
                4: f"  [probe.cpp:18:1] {MATH};\n  i = i + 1;",
                5: "  return;",
            },
            ";; Loop 1\n;;  header 3, latch 4\n;;  depth 1, outer 0\n;;  nodes: 3 4\n",
        )
        code = code.replace("{\n", "{\n  uint32_t Wt;\n")
        self.assertEqual(names(analyze(code)), [])
        self.assertEqual(
            names(analyze(code.replace("Wt = 2", "Wt = 3"))), ["loop-invariant-init"]
        )

    def test_min_limit_does_not_invent_a_constant(self):
        from analyze import UpperBound, unsigned_min

        limit = unsigned_min(None, 1)
        self.assertIsInstance(limit, UpperBound)
        self.assertIsNone(value("i < m", dict(i=0, m=limit)))
        self.assertEqual(value("i < m", dict(i=1, m=limit)), 0)
        self.assertIsNone(value("m == 1", dict(m=limit)))
        self.assertEqual(unsigned_min(2, 1), 1)
        self.assertIsNone(unsigned_min(None, None))

    def test_compatible_callback_is_not_a_blanket_exemption(self):
        sqrt = "llk_math_eltwise_unary_sfpu_init<sqrt> (sqrt_init<false>)"
        legacy = "llk_math_eltwise_unary_sfpu_init<reciprocal> (qwen38_reciprocal_init<false>)"
        use = "_llk_math_eltwise_unary_sfpu_params_ (calculate_sqrt<false, 8, false, false>, 0, 4)"
        self.assertEqual(names(analyze(simple(sqrt, legacy, use))), [])
        for seq in (
            (legacy, use),
            (sqrt, legacy.replace("qwen38_reciprocal_init", "recip_init"), use),
            (sqrt, legacy, "llk_math_two_pass_sfpu_init ()", use),
        ):
            self.assertEqual(names(analyze(simple(*seq))), ["intervening-init"])

    def test_common_sfpu_still_requires_setup(self):
        sqrt = "llk_math_eltwise_unary_sfpu_init<sqrt> (sqrt_init<false>)"
        scalar = "_llk_math_eltwise_unary_sfpu_params_ (calculate_binop_with_scalar<false, 2, 8, false>, 0, 4)"
        copy = "_llk_math_eltwise_binary_sfpu_params_ (copy_dest_value<Int32, false, 8>, 0, 1, 2, 4)"
        for op in (scalar, copy):
            self.assertEqual(names(analyze(simple(op))), ["missing-init"])
            self.assertEqual(names(analyze(simple(sqrt, op))), [])
        self.assertEqual(
            names(analyze(simple(sqrt, scalar.replace(", 2,", ", 3,")))),
            ["intervening-init"],
        )

    def test_sdpa_pack_reduction_and_exp(self):
        init = "llk_math_sfpu_sdpa_reduce_row_init<false, false, Float16_b> ()"
        exp = "llk_math_eltwise_unary_sfpu_init<exponential> (exp_init<false, 0, true, false>)"
        reduce = (
            "llk_math_sfpu_sdpa_reduce_max_row<false, false, Float16_b, 8> (0, 1, 0)"
        )
        self.assertEqual(names(analyze(simple(init, exp, reduce), "PACK")), [])
        self.assertEqual(
            names(analyze(simple(exp, reduce), "PACK")), ["intervening-init"]
        )
        self.assertEqual(
            names(
                analyze(simple(init, exp, reduce.replace("false", "true", 1)), "PACK")
            ),
            ["argument-mismatch"],
        )
        self.assertEqual(
            names(analyze(simple(init, exp, reduce), "MATH")), ["intervening-init"]
        )

    def test_internal_fill_requires_the_declared_header(self):
        fill = "_llk_math_eltwise_unary_sfpu_params_ (_calculate_fill_, 0, 4)"
        doc = simple(fill)
        self.assertEqual(names(analyze(doc)), ["missing-init"])
        self.assertEqual(
            names(
                analyze(
                    doc.replace(
                        "probe.cpp",
                        "tt_metal/hw/inc/api/compute/experimental/mul_reduce_scalar.h",
                    )
                )
            ),
            [],
        )
        self.assertEqual(
            names(
                analyze(
                    doc.replace("probe.cpp", "other/experimental/mul_reduce_scalar.h")
                )
            ),
            ["missing-init"],
        )

    def test_identical_helper_calls_do_not_make_a_one_trip_loop_repeat(self):
        once = graph(
            "helper",
            {2: "3", 3: "4 5", 4: "3", 5: "1"},
            {
                2: "  i = 0;",
                3: "  if (i == 0)\n    goto <bb 4>;\n  else\n    goto <bb 5>;",
                4: f"  [probe.cpp:18:1] {MATH};\n  i = i + 1;",
                5: "  return;",
            },
            ";; Loop 1\n;;  header 3, latch 4\n;;  depth 1, outer 0\n;;  nodes: 3 4\n",
        )
        main = simple("helper ()", "helper ()")
        self.assertEqual(names(analyze(main + once)), [])
        self.assertEqual(
            names(analyze(main + once.replace("i == 0", "i <= 1"))),
            ["loop-invariant-init"],
        )

    def test_source_paths_are_normalized(self):
        from sfpi_cfg import location

        self.assertEqual(
            location("/work/models/d/kernels/../unified/k.hpp", 8),
            "models/d/unified/k.hpp:8",
        )

    def test_token_forwarded_by_value(self):
        convert = "DFBBindingToken<dfb::STRIDED, dfb::STRIDED>::operator uint32_t"
        demo = (
            simple("D.50 = *.LC1", "step (D.50)")
            + simple(
                f"cb = {convert} (&in)",
                UCFG,
                UINIT,
                UCALL.replace("(0, 0)", "(cb, 0)"),
                name="step",
                params="Token in",
            )
            + simple("_1 = this->id_", name=convert, params="Token * this")
        )
        origin = (
            "[probe.cpp:11:4] step (TARGET_EXPR <D.50, {.id_=2, .llk_metadata_={...}}>)"
        )

        def run(text):
            return analyze_text(demo, RULES, "bh", "UNPACK", ARR, text)

        clean = run(origin)
        self.assertFalse(clean["gaps"] + clean["unknown"] + clean["findings"])
        self.assertEqual(
            names(run(origin.replace("id_=2", "id_=1"))), ["format-mismatch"]
        )
        for variant in (
            "",
            origin.replace("D.50", "D.51"),
            origin.replace(":11:", ":12:"),
            origin + "\n" + origin,
        ):
            self.assertTrue(run(variant)["unknown"])

    def test_overloaded_constructors_only_ignore_inert_bodies(self):
        def ctor(uid, *calls):
            return (
                simple(*calls, name="Vec::Vec", params="Vec * this, int arg")
                .replace(
                    "funcdef_no=1)", f"funcdef_no=1, decl_uid={uid}, cgraph_uid={uid})"
                )
                .replace("void Vec::Vec (", f"voidD.42 Vec::VecD.{uid} (")
            )

        caller = simple("Vec::Vec (&v, 0)").replace(
            "void kernel_main (", "voidD.42 kernel_mainD.19 ("
        )
        self.assertFalse(analyze(caller + ctor(20) + ctor(21))["gaps"])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            analyze(caller + ctor(20) + ctor(21, MULT))

    def test_no_effect_callback_needs_complete_dispatch(self):
        wrapper = simple("f.40_1 = f", "f.40_1 ()", name="wrap", params="F f")
        callback = simple(name="ns::leaf<true>")
        root = simple("wrap (leaf<true>)")
        good = analyze(root + wrapper + callback)
        self.assertFalse(good["gaps"])
        self.assertTrue(good["callback_contracts"])
        second = simple("wrap (leaf<true>)", "wrap (unknown)")
        self.assertTrue(analyze(second + wrapper + callback)["gaps"])
        live = simple(MULT, name="ns::leaf<true>")
        self.assertTrue(analyze(root + wrapper + live)["gaps"])

    def test_print_alias_requires_body_and_preprocessed_declaration(self):
        from analyze import print_alias

        decl = (
            "static std::uintptr_t print_message(std::uintptr_t info_address_and_words, ...) "
            '__attribute__((alias("device_print_message"), unused));'
        )
        helper = simple(
            MULT,
            name="device_print_detail::device_print_message",
            params=", ".join("int p" + str(i) for i in range(8)),
        ).replace("(_Z,", "(device_print_message,")
        call = simple("device_print_detail::print_message (5)").replace(
            "probe.cpp", "tt_metal/hw/inc/api/debug/device_print.h"
        )
        dump = call + helper
        self.assertTrue(print_alias(dump, decl))
        self.assertFalse(print_alias(call, decl))
        self.assertFalse(print_alias(dump, decl + decl))
        self.assertFalse(
            print_alias(dump, decl.replace("device_print_message", "other"))
        )
        self.assertTrue(analyze(dump)["gaps"])
        bound = dict(ARR, print_alias=True)
        self.assertTrue(analyze(call, arrays=bound)["gaps"])
        self.assertTrue(
            analyze(dump.replace("device_print.h", "other.h"), arrays=bound)["gaps"]
        )
        result = analyze(dump, arrays=bound)
        self.assertFalse(result["gaps"])
        self.assertTrue(result["callback_contracts"])
        self.assertEqual(names(result), ["missing-init"])

    def test_external_scalar_is_source_scoped(self):
        dump = simple("_1 = get_common_arg_val<long unsigned int> (0)")
        self.assertTrue(analyze(dump)["gaps"])
        at = RULES["external_reads"][0]["caller"]
        result = analyze(dump.replace("probe.cpp", at))
        self.assertFalse(result["gaps"])
        self.assertTrue(result["external_reads"])

    def test_custom_mm_dimensions_and_layout(self):
        op = "llk_unpack_AB_custom_mm<false> (0, 1, 2, 3, 1, 4)"
        init = "llk_unpack_AB_custom_mm_init<false, true> (0, 1, 4)"
        self.assertEqual(names(analyze(simple(op), "UNPACK")), ["missing-init"])
        self.assertFalse(names(analyze(simple(init, op), "UNPACK")))
        self.assertEqual(
            names(analyze(simple(init, op.replace(", 4)", ", 8)")), "UNPACK")),
            ["argument-mismatch"],
        )
        first = "llk_math_custom_mm_init<false, Default, false> (0, 1, 4)"
        second = "llk_math_custom_mm<DenseSplitAcc> (0, 1, 0, 1, 4)"
        self.assertEqual(names(analyze(simple(first, second))), ["argument-mismatch"])

    def test_reuse_aliases_use_the_real_unpack_mode(self):
        init = "llk_unpack_A_sdpa_init<4, NONE, false, NONE, false> (0, 0, 0)"
        self.assertFalse(names(analyze(simple(UCFG, init, UCALL), "UNPACK")))
        self.assertEqual(
            names(
                analyze(simple(UCFG, init, UCALL.replace("false", "true")), "UNPACK")
            ),
            ["argument-mismatch"],
        )
        self.assertTrue(analyze(simple(init), "UNPACK", "wh")["gaps"])
        init = "llk_unpack_A_bcast_dest_reuse_init<2, COL> (0, 0, 0)"
        op = "llk_unpack_A<COL, true, DEST_TO_SRCB> (0, 1)"
        self.assertFalse(
            names(
                analyze(simple(UCFG, init, op, "llk_unpack_A_uninit<COL> ()"), "UNPACK")
            )
        )

    def test_pack_explicit_geometry_has_no_cb_argument(self):
        init = "llk_pack_untilize_init_impl<2, 2, true, 16, false> (5, 5, 16, 4)"
        op = "llk_pack_untilize_impl<2, 2, true, 16, 0, false> (1, 333)"
        reset = "llk_pack_untilize_uninit (0)"
        result = analyze(simple(init, op, reset), "PACK")
        self.assertFalse(result["findings"] + result["unknown"])
        self.assertEqual(names(analyze(simple(init, op), "PACK")), ["missing-uninit"])
        self.assertEqual(
            names(analyze(simple(init, op.replace("<2, 2", "<2, 4"), reset), "PACK")),
            ["argument-mismatch"],
        )

    def test_extra_entry_pairs(self):
        for rule in RULES["operations"]:
            if rule["sanitizer"] or rule.get("also_accept") or rule.get("when"):
                continue
            for op in rule["execute"]:
                with self.subTest(op=op):
                    call = op + " ()"
                    thread = rule["thread"]
                    self.assertIn("missing-init", names(analyze(simple(call), thread)))
                    pair = [rule["init"] + " ()", call]
                    if rule.get("reset"):
                        pair.append(rule["reset"] + " ()")
                    self.assertFalse(names(analyze(simple(*pair), thread)))

    def test_sentinel_initial_state(self):
        from analyze import sentinel_default

        text = "static ComputeKernelSentinelImpl<true> inst; SentinelCore m_core; bool m_enabled = true;"
        self.assertEqual(sentinel_default(text), 1)
        self.assertEqual(sentinel_default(text.replace("= true", "= false")), 0)
        self.assertIsNone(sentinel_default(text.replace("<true>", "<false>")))
        self.assertIsNone(sentinel_default(text + " bool m_enabled = false;"))

    def test_singleton_rejects_direct_users(self):
        from analyze import functions, singleton_access

        spec = RULES["sentinel"]
        table = simple(name=spec["name"] + "instance")
        self.assertTrue(singleton_access(functions(table + simple()), spec))
        table += simple(spec["owner"] + "disable (ptr)")
        self.assertFalse(singleton_access(functions(table), spec))

    def test_two_pass_statistics_restore(self):
        init = "llk_math_two_pass_sfpu_init ()"
        load = "llk_math_welfords_sfpu_load_mean_m2_from_dst (1)"
        self.assertFalse(names(analyze(simple(init, load))))
        self.assertEqual(names(analyze(simple(load))), ["missing-init"])
        update = "llk_math_welfords_sfpu_calculate_welfords_tile_<0> (0, 0, lut)"
        self.assertEqual(names(analyze(simple(init, update))), ["intervening-init"])

    def test_indirect_call_without_thunk_is_a_gap(self):
        wrapper = simple(
            "_1 = this->accumulator_pop_front",
            "_1 (buf, 1)",
            name="compute_kernel_lib::AccumulationConfig::pop_front",
            params="void * this, int n",
        )
        caller = simple("compute_kernel_lib::AccumulationConfig::pop_front (buf, 1)")
        result = analyze(caller + wrapper)
        self.assertTrue(result["gaps"])
        self.assertFalse(result["callback_contracts"])

    def test_copy_aggregate_into_helper(self):
        leaf = graph(
            "shape",
            {2: "1"},
            {2: "  <retval>.rows = r;\n  <retval>.cols = 1;\n  return <retval>;"},
            params="int r",
        )
        use = graph(
            "run",
            {2: "3 4", 3: "4", 4: "1"},
            {
                2: "  n = dims.rows;\n  if (n > 1)\n    goto <bb 3>;\n  else\n    goto <bb 4>;",
                3: f"  [test.cpp:10:2] {MATH};",
                4: f"  [test.cpp:11:2] {MULT};\n  return;",
            },
            params="struct Shape dims",
        )
        for stmt in ("D.50.rows = 2;", "D.50 = shape (2); [return slot optimization]"):
            entry = graph(
                "kernel_main", {2: "1"}, {2: "  " + stmt + "\n  run (D.50);\n  return;"}
            )
            self.assertFalse(names(analyze(entry + use + leaf)))
            self.assertEqual(
                names(
                    analyze(
                        entry.replace("2;", "1;").replace("shape (2)", "shape (x)")
                        + use
                        + leaf
                    )
                ),
                ["missing-init"],
            )

    def test_statistics_and_unary_share_the_sfpu(self):
        a = "llk_math_welfords_sfpu_init ()"
        b = "llk_math_two_pass_sfpu_init ()"
        step = "llk_math_two_pass_sfpu_update_rows<true> (0, 0, 1)"
        self.assertEqual(names(analyze(simple(step))), ["missing-init"])
        self.assertEqual(names(analyze(simple(b, a, step))), ["intervening-init"])
        self.assertFalse(names(analyze(simple(a, b, step))))
        run = "_llk_math_eltwise_unary_sfpu_params_ (calculate_exponential<false, false, false, 8, true>, 0, 4)"
        self.assertEqual(names(analyze(simple(a, run))), ["intervening-init"])

    def test_const_casts_and_dfb_by_id(self):
        self.assertEqual(value("(const uint32_t) x", {"x": 1}), 1)
        self.assertIsNone(value("(const uint32_t) x", {"x": -1}))
        ctor = simple(
            "this->logical_dfb_id_ = logical_dfb_id",
            name="DataflowBuffer::DataflowBuffer",
            params="DataflowBuffer * this, uint32_t logical_dfb_id",
        )
        get = simple(name="DataflowBuffer::get_id", params="DataflowBuffer * this")
        caller = simple(
            UCFG,
            UINIT,
            "DataflowBuffer::DataflowBuffer (&dfb, 1)",
            "i = DataflowBuffer::get_id (&dfb)",
            "cb = (const uint32_t) i",
            "llk_unpack_A<NONE, false> (cb, 0)",
        )
        self.assertIn("format-mismatch", names(analyze(caller + ctor + get, "UNPACK")))
        self.assertTrue(
            analyze(caller.replace("&dfb, 1", "&dfb, x") + ctor + get, "UNPACK")[
                "unknown"
            ]
        )

    def test_predicate_uses_only_a_proven_leaf(self):
        leaf = graph(
            "first",
            {2: "1"},
            {2: "  tmp = i == 0;\n  return tmp;"},
            params="unsigned int i",
        )
        branch = graph(
            "kernel_main",
            {2: "3 4", 3: "4", 4: "1"},
            {
                2: "  a = first (0);\n  if (a != 0)\n    goto <bb 3>;\n  else\n    goto <bb 4>;",
                3: f"  [test.cpp:10:2] {MATH};",
                4: f"  [test.cpp:11:2] {MULT};\n  return;",
            },
        )
        self.assertFalse(names(analyze(branch + leaf)))
        self.assertEqual(
            names(analyze(branch + leaf.replace("i == 0", "i != 0"))), ["missing-init"]
        )
        self.assertEqual(
            names(analyze(branch.replace("first (0)", "first (x)") + leaf)),
            ["missing-init"],
        )

    def test_fill_has_independent_state(self):
        fill = "llk_math_eltwise_unary_sfpu_init<fill> ()"
        use_fill = "_llk_math_eltwise_unary_sfpu_params_ (_calculate_fill_, 0, 4)"
        where = "llk_math_eltwise_ternary_sfpu_init<where> (_init_where_<true>)"
        use_where = "_llk_math_eltwise_ternary_sfpu_params_ (_calculate_where_<true, Float16_b, 8>, 0, 1, 2, 3, 4)"
        for p, q in ((where, fill), (fill, where)):
            row = analyze(simple(p, q, use_where, use_fill))
            self.assertFalse(row["findings"] + row["unknown"])
        self.assertEqual(names(analyze(simple(where, use_fill))), ["missing-init"])
        self.assertEqual(names(analyze(simple(fill, use_where))), ["missing-init"])

    def test_pack_init_inside_descriptor_overload(self):
        desc = "ckernel::experimental::LLKMemDescriptor{DataFormat::Float16_b, ckernel::TensorShape{16, 16, 2, 2}}"
        configure = f"llk_pack_hw_configure<false, {desc}>"
        init = f"llk_pack_init<{desc}, false, Default> ()"
        use = f"llk_pack<{desc}, false, Default> (0, 8888)"
        kernel = simple(configure + " ()", use)
        row = analyze(kernel + simple(init, name=configure), "PACK")
        self.assertEqual(row["gaps"] + row["findings"], [])
        self.assertTrue(analyze(kernel, "PACK")["gaps"])
        self.assertIn(
            "missing-init",
            names(analyze(simple("llk_pack_hw_configure (1)", use), "PACK")),
        )

    def test_custom_sdpa_pairs(self):
        init = "llk_math_matmul_init_no_mop<HiFi4, 0> (0, 1, 0, 2, 3)"
        use = "llk_math_matmul_no_mop<HiFi4, 0> (0, 1, 4, 2, 3)"
        self.assertFalse(names(analyze(simple(init, use))))
        self.assertFalse(
            names(analyze(simple(init.replace("_init_", "_reinit_"), use)))
        )
        self.assertEqual(
            names(analyze(simple(init, use.replace("2, 3)", "2, 1)")))),
            ["argument-mismatch"],
        )
        self.assertTrue(analyze(simple(init, use.replace("2, 3)", "2, x)")))["unknown"])
        self.assertEqual(names(analyze(simple(use))), ["missing-init"])
        mul = "llk_math_eltwise_binary_mul_bcast_cols"
        init = mul + "_init_custom<LoFi> (0, 1)"
        use = mul + "_custom<LoFi> (0, 2)"
        self.assertFalse(names(analyze(simple(init, use))))
        self.assertEqual(
            names(analyze(simple(init, use.replace("LoFi", "HiFi4")))),
            ["argument-mismatch"],
        )

    def test_one_read_across_two_helpers(self):
        def branch(name, call):
            return graph(
                name,
                {2: "3 4", 3: "4", 4: "1"},
                {
                    2: "  if (v == 1)\n    goto <bb 3>;\n  else\n    goto <bb 4>;",
                    3: f"  [impl.h:9:4] {call};",
                    4: "  return;",
                },
                params="unsigned int v",
            )

        common = branch("prepare", MATH) + branch("use", MULT)
        entry = simple("x = get_arg_val<unsigned int> (0)", "prepare (x)", "use (x)")
        self.assertFalse(names(analyze(entry + common)))
        different = entry.replace("use (x)", "use (y)")
        self.assertEqual(names(analyze(different + common)), ["missing-init"])
        self.assertEqual(
            names(analyze(entry + common.replace("if (v == 1)", "if (v != 1)", 1))),
            ["missing-init"],
        )

    def test_inline_guard_requires_evidence(self):
        from analyze import startup_flags

        source = "inline bool started = false;\nif (!started) {\n started = true;\n}"
        cfg = "x = startedD.123; startedD.123 = 1;"
        self.assertEqual(startup_flags(cfg, source), {"started": 0})
        self.assertEqual(startup_flags(cfg + " y = startedD.999;", source), {})
        self.assertEqual(startup_flags(cfg, source + "\n escape(&started);"), {})
        branch = graph(
            "kernel_main",
            {2: "3 4", 3: "4", 4: "1"},
            {
                2: "  x = started;\n  y = ~x;\n  if (y != 0)\n    goto <bb 3>;\n  else\n    goto <bb 4>;",
                3: f"  [test.cpp:4:2] started = 1;\n  [test.cpp:5:2] {MATH};",
                4: f"  [test.cpp:6:2] {MULT};\n  return;",
            },
        )
        self.assertFalse(
            names(analyze(branch, arrays=ARR | {"initial_flags": {"started": 0}}))
        )
        self.assertEqual(names(analyze(branch)), ["missing-init"])

    def test_unpacker_selection_matches_llk_asserts(self):
        for arch in ("wh", "bh"):
            for mode, cb in [
                ("NONE, false, NONE, false", 0),
                ("COL, false, NONE, false", 1),
                ("COL, false, NONE, true", 0),
                ("NONE, true, DEST_TO_SRCA, false", 1),
                ("ROW, false, DEST_TO_SRCB, false", 0),
                ("NONE, false, DEST_TO_SRCA, false", 0),
            ]:

                def run(index):
                    init = f"llk_unpack_A_init<{mode}> (0, 0, {index})"
                    op = f"llk_unpack_A<{mode}> ({index}, 0)"
                    return analyze(simple(UCFG, init, op), "UNPACK", arch)

                self.assertNotIn("format-mismatch", names(run(cb)))
                self.assertIn("format-mismatch", names(run(1 - cb)))

    def test_descriptor_overloads(self):
        a = "ckernel::experimental::LLKMemDescriptor{DataFormat::Float16_b, ckernel::TensorShape{16, 16, 2, 2}}"
        b = a.replace("Float16_b", "Float32")
        self.assertEqual(split_args(a + ", " + b), (a, b))
        configure = f"llk_unpack_hw_configure<false, {b}, {a}> ()"
        init = f"llk_unpack_AB_matmul_init<{a}, {b}> (0, 1, 2, 3, 5000, 6000)"
        execute = f"llk_unpack_AB_matmul<{a}, {b}> (5000, 6000, 0, 1, 1, 2, 3)"
        result = analyze(simple(configure, init, execute), "UNPACK")
        self.assertFalse(result["findings"] + result["unknown"])
        self.assertIn(
            "format-mismatch",
            names(analyze(simple(configure.replace(b, a), init, execute), "UNPACK")),
        )
        self.assertIn(
            "argument-mismatch",
            names(
                analyze(
                    simple(configure, init, execute.replace("2, 3)", "2, 4)")), "UNPACK"
                )
            ),
        )
        op = f"llk_math_matmul_init<{a}, {a}, HiFi4, 0> (0, 1, 2)"
        self.assertFalse(names(analyze(simple(op, MULT))))
        self.assertEqual(
            names(analyze(simple(op.replace("HiFi4", "LoFi"), MULT))),
            ["argument-mismatch"],
        )

    def test_transpose_and_static_arguments(self):
        init = "llk_math_transpose_dest_init<true, false> ()"
        op = "llk_math_transpose_dest<true, false> (0)"
        for arch in ("bh", "wh"):
            self.assertFalse(names(analyze(simple(init, op), arch=arch)))
            self.assertEqual(
                names(analyze(simple(init, op.replace("false", "true")), arch=arch)),
                ["argument-mismatch"],
            )
            self.assertEqual(
                names(analyze(simple(init, MATH, op), arch=arch)), ["intervening-init"]
            )

    def test_shared_reduce_teardown(self):
        for suffix in ("", "_runtime"):
            stem = "llk_math_reduce_block_max_row"
            init = stem + "_init" + suffix + "<true> (0, 1, 2)"
            op = stem + suffix + "<true> (0, 1)"
            end = "llk_math_reduce_uninit ()"
            self.assertFalse(names(analyze(simple(init, op, end))))
            self.assertEqual(
                names(analyze(simple(init, op, end, op))), ["missing-init"]
            )
            self.assertEqual(names(analyze(simple(MATH, end))), ["intervening-init"])

    def test_fast_untilize_restore_protocol(self):
        init = "llk_pack_fast_untilize_init<4, 4> (0)"
        regular = "llk_pack_init (0)"
        reset = "llk_pack_fast_untilize_uninit (0)"
        pack = "llk_pack (0, 0)"
        setup = "llk_pack_hw_configure (0)"
        self.assertFalse(
            names(analyze(simple(setup, init, regular, reset, pack), "PACK"))
        )
        self.assertEqual(
            names(analyze(simple(setup, init, regular, pack), "PACK")),
            ["missing-uninit"],
        )
        self.assertEqual(
            names(analyze(simple(setup, init, regular), "PACK")), ["missing-uninit"]
        )

    def test_late_configure(self):
        setup = "llk_pack_hw_configure (0)"
        do_init = "llk_pack_init (0)"
        self.assertFalse(names(analyze(simple(setup, do_init), "PACK")))
        self.assertEqual(
            names(analyze(simple(do_init, setup), "PACK")), ["late-configure"]
        )
        self.assertEqual(
            names(analyze(simple(UINIT, UCFG), "UNPACK")), ["late-configure"]
        )

    def test_min_max_selection_and_broadcast(self):
        prefix = "ckernel::llk_math_eltwise_"
        op = "_llk_math_eltwise_"
        for family, mode in (("binary", "max"), ("unary", "unary_max")):
            init = prefix + family + "_sfpu_init<" + mode + "> ()"
            run = (
                op
                + family
                + "_sfpu_params_ (calculate_"
                + family
                + "_max_min<true>, 0, 1)"
            )
            self.assertFalse(names(analyze(simple(init, run))))
            self.assertEqual(
                names(analyze(simple(init, run.replace("true", "false")))),
                ["intervening-init"],
            )
        init = prefix + "binary_sfpu_init<unused> (_sfpu_binary_bcast_init_<COL>)"
        run = (
            op
            + "binary_sfpu_params_ (_calculate_sfpu_binary_bcast_full_tile_<ADD, COL>, 0, 1)"
        )
        self.assertFalse(names(analyze(simple(init, run))))
        self.assertEqual(
            names(analyze(simple(init, run.replace("COL", "ROW")))),
            ["argument-mismatch"],
        )

    def test_path_through_parameterized_helper_and_shim(self):
        body = graph(
            "named<1>",
            {2: "3 4", 3: "4", 4: "1"},
            {
                2: "  if (x != 0)\n    goto <bb 3>;\n  else\n    goto <bb 4>;",
                3: f"  [probe.h:6:2] {MATH};",
                4: f"  [probe.h:8:2] {MULT};\n  return;",
            },
            params="uint32_t x",
        )
        for x, wanted in [("1", []), ("0", ["missing-init"]), ("n", ["missing-init"])]:
            result = analyze(simple(f"named<1> ({x})") + body)
            self.assertEqual(names(result), wanted)
            if wanted:
                self.assertEqual(result["findings"][0]["at"], "probe.h:8")

    def test_init_argument_and_prior_site(self):
        self.assertEqual(names(analyze(simple(MATH, MULT))), [])
        row = analyze(simple(MATH, MULT.replace("1, 2", "1, 3")))["findings"][0]
        self.assertEqual(
            (row["rule"], row["prior"], row["at"]),
            ("argument-mismatch", "probe.cpp:11", "probe.cpp:12"),
        )

    def test_runtime_is_unknown_even_across_helpers(self):
        helper = simple(
            "llk_math_matmul<HiFi4> (0, 1, tile_count)",
            name="helper",
            params="uint32_t tile_count",
        )
        row = analyze(simple(MATH, "helper (unknown_count)") + helper)
        self.assertEqual(names(row), [])
        self.assertEqual(row["unknown"][0]["rule"], "unknown-argument")

    def test_unsigned_first_use_guard(self):
        code = graph(
            "kernel_main",
            {2: "3 7", 3: "4 6", 4: "6", 6: "7", 7: "1"},
            {
                2: "  [probe.cpp:1:1] end = start + size;\n  if (i < end)\n    goto <bb 3>;\n  else\n    goto <bb 7>;",
                3: "  if (i != 4294967295)\n    goto <bb 4>;\n  else\n    goto <bb 6>;",
                4: "  [probe.cpp:2:1] " + MATH + ";",
                6: "  [probe.cpp:3:1] " + MULT + ";",
                7: "  [probe.cpp:4:1] return;",
            },
        ).replace(
            "{\n  <bb 2>",
            "{\n  uint32_t i;\n  uint32_t start;\n  uint32_t size;\n  <bb 2>",
        )
        self.assertEqual(names(analyze(code)), [])
        for version in (
            code.replace("i < end", "i <= end"),
            code.replace("i < end", "i < wide"),
            code.replace("uint32_t size", "int size"),
            code.replace("4294967295", "4294967294"),
            code.replace("end = start", "ptr = &i;\n  end = start"),
        ):
            self.assertEqual(names(analyze(version)), ["missing-init"])

    def test_conditional_buffer_argument_preserves_both_branches(self):
        dump = graph(
            "kernel_main",
            {2: "3 4", 3: "5", 4: "5", 5: "1"},
            {
                2: "  if (flag == 0)\n    goto <bb 3>;\n  else\n    goto <bb 4>;",
                3: "  [a.cpp:3:2] iftmp.1 = 0;",
                4: "  [a.cpp:4:2] iftmp.1 = 1;",
                5: "  [a.cpp:5:2] consume (iftmp.1);",
            },
        )

        def check(src):
            return analyze(
                src
                + simple(
                    UCFG,
                    UINIT,
                    UCALL.replace("(0, 0)", "(in, 0)"),
                    name="consume",
                    params="uint32_t in",
                ),
                "UNPACK",
            )

        self.assertEqual(names(check(dump)), ["format-mismatch"])
        self.assertFalse(check(dump)["unknown"])
        control = dump.replace("iftmp.1 = 1", "iftmp.1 = 2")
        self.assertEqual(names(check(control)), [])
        self.assertFalse(check(control)["unknown"])
        unknown = check(dump.replace("iftmp.1 = 1", "iftmp.1 = runtime"))
        self.assertTrue(unknown["unknown"])
        self.assertEqual(names(unknown), [])

    def test_diagnostic_literal_does_not_change_call_or_arity(self):
        text = r'"ZEROACC [0, 1023], half (32, or 16), \"x = y\""'
        call = parse_statement(f"hal::detail::require (_8, {text})", "probe.cpp:1")
        self.assertEqual(call.key, ("hal::detail::require", 2))
        self.assertEqual(call.args, ("_8", text))
        self.assertEqual(call.lhs, "")

    def test_quoted_argument_preserves_helper_effects_and_unknowns(self):
        invocation = 'helper (1, "expected (a, b) = c")'
        helper = simple(MULT, name="helper", params="int ok, const char *msg")
        row = analyze(simple(invocation) + helper)
        self.assertEqual(row["gaps"], [])
        self.assertEqual(names(row), ["missing-init"])
        self.assertEqual(
            analyze(simple(invocation))["gaps"],
            ["probe.cpp:11: unresolved call helper"],
        )

    def test_buffer_token_uses_paired_literal_not_constant_pool_index(self):
        ctor = "DataflowBuffer::DataflowBuffer<dfb::STRIDED, dfb::STRIDED>"
        dump = (
            simple(
                "D.23 = *.LC1",
                f"{ctor} (&buf, D.23)",
                "alias = &buf",
                "id = DataflowBuffer::get_id (alias)",
                UCFG,
                UINIT,
                UCALL.replace("(0, 0)", "(id, 0)"),
            )
            + simple(name=ctor, params="Buffer *this, Token t")
            + simple(name="DataflowBuffer::get_id", params="Buffer *this")
        )
        origin = (
            "[probe.cpp:12:4] " + ctor + " (&buf, TARGET_EXPR <D.23, {.id_=2, ...}>)"
        )

        def check(text):
            return analyze_text(dump, RULES, "bh", "UNPACK", ARR, text)

        correct = check(origin)
        self.assertFalse(correct["gaps"] or correct["unknown"] or names(correct))
        bad = check(origin.replace("id_=2", "id_=1"))
        self.assertEqual(names(bad), ["format-mismatch"])
        for missing in (
            "",
            origin.replace("D.23", "D.24"),
            origin.replace("&buf", "&other"),
            origin.replace(":12:", ":13:"),
            origin.replace("id_=2", "id_=n"),
            origin + "\n" + origin.replace("id_=2", "id_=1"),
        ):
            row = check(missing)
            self.assertFalse(names(row))
            self.assertEqual(row["unknown"][0]["rule"], "unknown-format")

    def test_unknown_helper_and_intrinsic(self):
        row = analyze(simple("__builtin_rvtt_ttinsn (0)", "lost ()"))
        self.assertEqual(row["gaps"], ["probe.cpp:12: unresolved call lost"])
        row = analyze(
            simple("helper ()") + simple("llk_math_other_init ()", name="helper")
        )
        self.assertIn("unmodeled llk_math_other_init", row["gaps"][0])

    def test_deprecation_preserves_wrapper_effects(self):
        dump = simple("ckernel::mm_init<> ()", MULT) + simple(
            MATH, name="ckernel::mm_init<>"
        )
        self.assertEqual(names(analyze(dump)), ["deprecated-init"])

    def test_uninit_and_intervening(self):
        init = "llk_unpack_tilize_init (0, 1)"
        reset = "llk_unpack_tilize_uninit (0)"
        self.assertEqual(
            names(analyze(simple(UCFG, init, reset, UINIT, UCALL), "UNPACK")), []
        )
        self.assertEqual(
            names(analyze(simple(UCFG, init, UINIT, UCALL), "UNPACK")),
            ["missing-uninit"],
        )
        self.assertEqual(
            names(analyze(simple(UCFG, UINIT, init, UCALL, reset), "UNPACK")),
            ["intervening-init"],
        )

    def test_execute_can_change_cb(self):
        good = simple(UCFG, UINIT, UCALL.replace("(0, 0)", "(2, 0)"))
        bad = good.replace("(2, 0)", "(1, 0)")
        self.assertEqual(names(analyze(good, "UNPACK")), [])
        self.assertEqual(names(analyze(bad, "UNPACK")), ["format-mismatch"])

    def test_conditional_reconfiguration_does_not_repair_existing_mismatch(self):
        old = "llk_unpack_hw_configure (1, 0)"
        noop = "llk_unpack_reconfig_data_format_srca<false, IGNORE> (0, 2)"
        expected = ["format-mismatch"]
        self.assertEqual(
            names(analyze(simple(old, noop, UINIT, UCALL), "UNPACK")), expected
        )
        real = noop.replace("0, 2", "1, 2")
        self.assertEqual(names(analyze(simple(old, real, UINIT, UCALL), "UNPACK")), [])
        unknown = noop.replace("0, 2", "n, 2")
        row = analyze(simple(old, unknown, UINIT, UCALL), "UNPACK")
        self.assertFalse(names(row))
        self.assertTrue(row["unknown"])

    def test_tilize_stride_boundaries(self):
        seq = (
            "llk_pack_hw_configure (0)",
            "llk_pack_init<Tilize> (0, 1, 0)",
            "llk_pack_reconfig_data_format (2)",
            "llk_pack (0, 2)",
        )
        self.assertEqual(names(analyze(simple(*seq), "PACK")), ["tilize-stride"])
        self.assertEqual(names(analyze(simple(*seq), "PACK", "wh")), [])
        self.assertEqual(
            names(
                analyze(
                    simple(*seq), "PACK", arrays=dict(ARR, pack_tile_c_dim=(16, 16, 16))
                )
            ),
            [],
        )
        for fmt in [10, 14, 26, 30]:
            self.assertEqual(
                names(
                    analyze(
                        simple(*seq), "PACK", arrays=dict(ARR, unpack_src_format=(fmt,))
                    )
                ),
                [],
            )
        noop = (*seq[:2], "llk_pack_reconfig_data_format (0, 2)", seq[3])
        self.assertEqual(names(analyze(simple(*noop), "PACK")), [])
        restored = (*seq[:3], seq[1], seq[3])
        self.assertEqual(names(analyze(simple(*restored), "PACK")), [])

    def test_cast_is_conservative(self):
        self.assertEqual(value("(long unsigned int) flag", {"flag": 0}), 0)
        self.assertIsNone(value("(long unsigned int) flag", {"flag": -1}))
        self.assertIsNone(value("(unsigned char) x", {"x": 257}))
        self.assertIsNone(value("x / 0", {"x": 1}))

    def test_loop_requires_mandatory_backedge_and_hoistability(self):
        loop = (
            ";; Loop 1\n;;  header 3, latch 5\n;;  depth 1, outer 0\n;;  nodes: 3 4 5\n"
        )
        chunks = {
            2: "  i = 0;",
            3: "  if (i == 0)\n    goto <bb 4>;\n  else\n    goto <bb 5>;",
            4: f"  [probe.cpp:18:1] {MATH};",
            5: "  i = i + 1;\n  if (i < 3)\n    goto <bb 3>;\n  else\n    goto <bb 6>;",
            6: "  return;",
        }
        edges = {2: "3", 3: "4 5", 4: "5", 5: "3 6", 6: "1"}
        for x in ("0", "50"):
            conditional = graph("kernel_main", edges, chunks, loop).replace(
                "i == 0", "i == " + x
            )
            self.assertEqual(names(analyze(conditional)), [])
        edges[3] = "4"
        chunks[3] = ""
        mandatory = graph("kernel_main", edges, chunks, loop)
        row = analyze(mandatory)
        self.assertEqual(names(row), ["loop-invariant-init"])
        self.assertEqual(row["findings"][0]["severity"], "warning")
        self.assertEqual(names(analyze(mandatory.replace("0, 1, 0", "i, 1, 0"))), [])

    def test_conditional_helper_in_loop(self):
        loop = ";; Loop 1\n;;  header 3, latch 3\n;;  depth 1, outer 0\n;;  nodes: 3\n"
        main = graph(
            "kernel_main",
            {2: "3", 3: "3 4", 4: "1"},
            {
                2: "  i = 0;",
                3: "  [probe.cpp:10:1] maybe (i);\n  i = i + 1;\n  if (i < 3)\n    goto <bb 3>;\n  else\n    goto <bb 4>;",
                4: "  return;",
            },
            loop,
        )
        helper = graph(
            "maybe",
            {2: "3 4", 3: "4", 4: "1"},
            {
                2: "  if (i == 0)\n    goto <bb 3>;\n  else\n    goto <bb 4>;",
                3: f"  [probe.h:5:1] {MATH};",
                4: "  return;",
            },
            params="uint32_t i",
        )
        self.assertEqual(names(analyze(main + helper)), [])

    def test_math_copy_and_diagonal(self):
        m = "llk_math_eltwise_unary_datacopy"
        a = f"{m}_init<A2D, false, NONE, false, false, true> (0)"
        b = f"{m}<A2D, false, NONE, false, false> (0, 0)"
        self.assertEqual(names(analyze(simple(a, b))), ["argument-mismatch"])
        calls = (
            "llk_pack_hw_configure (0)",
            "llk_pack_untilize_init<2, 2, true> (0)",
            "llk_pack_untilize<2, 2, false> (0, 0)",
            "llk_pack_untilize_uninit (0)",
        )
        self.assertEqual(names(analyze(simple(*calls), "PACK")), ["argument-mismatch"])

    def test_sfpu_unknown_and_unique_callback(self):
        head = simple(
            "ckernel::llk_math_eltwise_binary_sfpu_init<SfpuType::unused, void (&)()> (sfpu_binary_init)",
            "_llk_math_eltwise_binary_sfpu_params_<void (&)()> (calculate_sfpu_binary_mul, 0, 1, 0, 4)",
        )
        use_mul = simple(
            name="ckernel::sfpu::sfpu_binary_init<false, ckernel::BinaryOp::MUL>"
        )
        use_add = use_mul.replace("MUL", "ADD")
        self.assertEqual(analyze(head + use_mul)["unknown"], [])
        self.assertEqual(names(analyze(head + use_add)), ["argument-mismatch"])
        for d in (head, head + use_mul + use_add):
            self.assertEqual(analyze(d)["unknown"][0]["rule"], "unknown-sfpu")
            self.assertEqual(names(analyze(d)), [])

    def test_sfpu_callback_modes_and_arguments(self):
        init = "ckernel::llk_math_eltwise_unary_sfpu_init<exponential> (exp_init<false, 0, true, false>)"
        run = "_llk_math_eltwise_unary_sfpu_params_ (calculate_exponential<false, false, false, 8, true>, 0, 4)"
        for thread in ("MATH", "PACK"):
            self.assertFalse(names(analyze(simple(init, run), thread)))
            changed = run.replace("<false,", "<true,")
            self.assertEqual(
                names(analyze(simple(init, changed), thread)), ["argument-mismatch"]
            )
            self.assertFalse(names(analyze(simple(init, run), "UNPACK")))
            self.assertTrue(
                analyze(simple(init, run.replace("<false,", "<1.0,")), thread)[
                    "unknown"
                ]
            )
        init = "ckernel::llk_math_eltwise_ternary_sfpu_init<where> (_init_where_<true>)"
        run = "_llk_math_eltwise_ternary_sfpu_params_ (_calculate_where_<true, Float16_b, 8>, 0, 1, 2, 3, 4)"
        self.assertFalse(names(analyze(simple(init, run))))
        self.assertEqual(names(analyze(simple(run))), ["missing-init"])

    def test_unknown_target(self):
        row = analyze(simple("_llk_math_eltwise_unary_sfpu_params_ (unlisted, 0, 4)"))
        self.assertEqual(row["unknown"][0]["rule"], "unknown-sfpu")

    def test_truncated_or_wrong_entry(self):
        for dump in [
            "",
            simple(MATH)[:-4],
            simple(name="other"),
            simple().replace("succs { 1 }", "succs { 37 }"),
        ]:
            with self.assertRaises(ValueError):
                analyze(dump)

    def test_missing_trisc_or_wrong_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            group = root / "bh/entry"
            unit = group / "trisc0"
            unit.mkdir(parents=True)
            (unit / "sfpi.cfg").write_text(simple())
            self.assertTrue(all("error" in r for r in analyze_tree(root, RULES)))
            (group / "chlkc_descriptors.h").write_text(
                "constexpr int unpack_src_format[1] = {5};"
            )
            flags = [
                "-DARCH_BLACKHOLE",
                "-DUCK_CHLKC_UNPACK",
                "-DCOMPILE_FOR_TRISC=0",
                "-mcpu=tt-bh-tensix",
            ]
            (unit / "argv.json").write_text(json.dumps(flags))
            rows = analyze_tree(root, RULES)
            self.assertEqual(
                [r["thread"] for r in rows if "error" not in r], [THREADS[0]]
            )
            (unit / "argv.json").write_text(json.dumps(flags + ["-DARCH_WORMHOLE"]))
            self.assertIn("error", analyze_tree(root, RULES)[0])

    def test_missing_locations_and_incomplete_matrix(self):
        dump = simple(
            "llk_pack_hw_configure (0)",
            "llk_pack_init<Tilize> (0, 1, 0)",
            "llk_pack_reconfig_data_format (2)",
            "llk_pack (0, 2)",
        )
        with self.assertRaisesRegex(ValueError, "-lineno"):
            analyze(LOC.sub("", dump), "PACK")
        partial = analyze(dump.replace("[probe.cpp:13:4] ", ""), "PACK")
        self.assertTrue(partial["gaps"])
        self.assertEqual(names(partial), ["tilize-stride"])
        rows = [
            {"arch": a, "kernel": f"dimension_{v}", "thread": t, "findings": []}
            for a in ("wh", "bh")
            for v in (0, 1)
            for t in THREADS
        ]
        rows[3]["findings"] = [
            dict(
                rule="argument-mismatch",
                at="order_cases.cpp:3",
                prior="order_cases.cpp:1",
                severity="error",
            )
        ]
        self.assertFalse(verify(rows, ["dimension"]))
        self.assertTrue(verify([]))
        self.assertTrue(verify(rows[1:], ["dimension"]))
        self.assertTrue(verify(rows + [rows[0]], ["dimension"]))

    def test_named_location_in_checkout(self):
        path = "tt_metal/tt-llk/infra/kernel_order/order_cases.cpp:48"
        self.assertEqual(source_site(path, "chlkc_math.cpp:5", "named_copy<0>"), path)
        self.assertEqual(
            source_site(
                "tt_metal/hw/inc/api/compute/pack.h:44", path, "ckernel::pack_tile"
            ),
            path,
        )

    def test_template_types(self):
        self.assertEqual(
            split_args("X<A, B>, void (&)(int, int), N"),
            ("X<A, B>", "void (&)(int, int)", "N"),
        )

    def test_single_operand_and_pack_init_output(self):
        cfg = "llk_unpack_hw_configure (0)"
        self.assertFalse(names(analyze(simple(cfg, UINIT, UCALL), "UNPACK")))
        seq = (
            "llk_pack_hw_configure (0)",
            "llk_pack_init<Default, false, false> (1, 1, 0)",
        )
        self.assertEqual(names(analyze(simple(*seq), "PACK")), ["format-mismatch"])
        self.assertEqual(
            names(analyze(simple(*seq, "llk_pack (0, 1)"), "PACK")), ["format-mismatch"]
        )
        self.assertFalse(
            names(analyze(simple(*seq).replace("false, false", "false, true"), "PACK"))
        )

    def test_overloads_with_same_demangled_name(self):
        def uid_graph(k, name, calls):
            return (
                simple(*calls, name=name)
                .replace(
                    "funcdef_no=1)", f"funcdef_no=1, decl_uid={k}, cgraph_uid={k})"
                )
                .replace(f"void {name} (", f"voidD.42 {name}D.{k} (")
            )

        one = uid_graph(11, "lambda<>", (MATH,))
        two = uid_graph(12, "lambda<>", (MULT,))
        entry = uid_graph(10, "kernel_main", ("lambda<>D.11 ()", "lambda<>D.12 ()"))
        self.assertFalse(names(analyze(entry + one + two)))
        self.assertEqual(
            names(analyze(entry.replace("D.11", "D.12") + one + two)), ["missing-init"]
        )

    def test_reset_requires_matching_operation_and_broadcast(self):
        init = "llk_unpack_A_init<COL, false> (0, 0, 1)"
        done = "llk_unpack_A_uninit<COL> ()"
        self.assertFalse(names(analyze(simple(UCFG, init, done), "UNPACK")))
        self.assertIn(
            "argument-mismatch",
            names(analyze(simple(UCFG, init, done.replace("COL", "ROW")), "UNPACK")),
        )
        self.assertEqual(
            names(analyze(simple(UCFG, init, UINIT), "UNPACK")), ["missing-uninit"]
        )
        reset = "llk_pack_fast_tilize_uninit (0)"
        self.assertEqual(
            names(analyze(simple(reset, "llk_pack (0, 0)"), "PACK")),
            ["missing-init", "missing-init"],
        )

    def test_deprecated_overload_and_shadow(self):
        for callee in [
            "mm_init",
            "custom::mm_init",
            "ckernel::copy_dest_values<Float16_b>",
        ]:
            self.assertFalse(names(analyze(simple(callee + " (0, 1)"))))
        self.assertEqual(
            names(analyze(simple("ckernel::copy_dest_values (0, 1)"))),
            ["deprecated-api"],
        )

    def test_sanitizer_drift(self):
        data = copy.deepcopy(RULES)
        data["operations"] = [next(r for r in data["operations"] if r["id"] == "pack")]
        header = "struct OperationPack : Operation<Exu::Pack, Hoistable::Yes>\n{\n struct NumTiles : Field<int> {};\n};"
        header += "\nusing PackOperations = OperationList<OperationPack>;\n"
        header += "template <> struct ExuOperations<Exu::Pack> { using type = PackOperations; };"
        self.assertEqual(check_sanitizer(data, header), [])
        for before, after in [
            ("OperationList<OperationPack>", "OperationList<>"),
            ("type = PackOperations", "type = FpuOperations"),
            ("Pack,", "Fpu,"),
            ("Yes", "No"),
            ("NumTiles", "NumTiles2"),
            ("OperationPack", "Missing"),
            ("struct NumTiles", "struct NewField : Field<int> {};\nstruct NumTiles"),
        ]:
            with self.assertRaises(ValueError):
                check_sanitizer(data, header.replace(before, after))


if __name__ == "__main__":
    unittest.main()
