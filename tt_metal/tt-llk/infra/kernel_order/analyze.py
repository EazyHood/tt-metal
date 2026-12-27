# SPDX-FileCopyrightText: © 2026 EazyHood
#
# SPDX-License-Identifier: Apache-2.0

"""Offline dataflow over per-thread pre-inlining SFPI control-flow graphs."""

from __future__ import annotations

import argparse
import json
import operator
import re
import sys
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from protocol import RULES, THREADS, Protocol, check_sanitizer, load_rules
from sfpi_cfg import (
    binding_ids,
    descriptors,
    functions,
    lookup,
    original_bindings,
    short_name,
)

ARITH = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "&": operator.and_,
    "|": operator.or_,
    "^": operator.xor,
    "==": operator.eq,
    "!=": operator.ne,
    ">": operator.gt,
    "<": operator.lt,
    "<=": operator.le,
    ">=": operator.ge,
    "/": operator.floordiv,
    "%": operator.mod,
}
DESCRIPTOR_CALLS = {
    "get_operand_src_format": "unpack_src_format",
    "get_operand_dst_format": "unpack_dst_format",
    "get_operand_num_faces": "unpack_tile_num_faces",
    "get_output_tile_c_dim": "pack_tile_c_dim",
}


class Flag(int):
    """An initialized C++ bool, for GCC's logical inversion written as '~'."""


@dataclass(frozen=True)
class RuntimeInput:
    location: tuple


def print_alias(cfg, preprocessed):
    """Match the variadic entry in api/debug/device_print.h to its emitted C symbol."""
    decl = (
        r"\bstatic\s+std::uintptr_t\s+print_message\s*\(\s*std::uintptr_t\s+info_address_and_words,\s*\.\.\.\)\s*"
        r'__attribute__\s*\(\(alias\("device_print_message"\),\s*unused\)\);'
    )
    symbol = (
        ";; Function device_print_detail::device_print_message (device_print_message,"
    )
    return cfg.count(symbol) == 1 and len(re.findall(decl, preprocessed)) == 1


def startup_flags(cfg, preprocessed):
    """Recognize only unambiguous inline bool guards in the actual preprocessed TU."""
    flags = {}
    for match in re.finditer(
        r"(?m)^[ \t]*inline bool (\w+) = (true|false);[ \t]*$", preprocessed
    ):
        name, initial = match.groups()
        references = [
            x.strip()
            for x in re.findall(rf"(?m)^.*\b{re.escape(name)}\b.*$", preprocessed)
        ]
        allowed = {
            match[0].strip(),
            f"if (!{name}) {{",
            f"if ({name}) {{",
            f"{name} = true;",
            f"{name} = false;",
        }
        ids = set(re.findall(rf"\b{re.escape(name)}D\.(\d+)\b", cfg))
        if (
            len(ids) == 1
            and references.count(match[0].strip()) == 1
            and set(references) <= allowed
            and len(references) > 1
        ):
            flags[name] = int(initial == "true")
    return flags


def sentinel_default(preprocessed):
    """Read the one enabled specialization's member initializer after preprocessing."""
    if preprocessed.count("static ComputeKernelSentinelImpl<true> inst;") != 1:
        return None
    fields = re.findall(r"\bbool m_enabled\s*=\s*(false|true)\s*;", preprocessed)
    if len(fields) == 1 and preprocessed.count("SentinelCore m_core;") == 1:
        return int(fields[0] == "true")
    return None


def singleton_access(table, spec):
    """Do not conflate a standalone SentinelCore in a test with the singleton."""
    owner, wrapper = spec["owner"], spec["name"]
    if (wrapper + "instance", 0) not in table:
        return False
    for key, group in table.items():
        if key[0].startswith((owner, wrapper)):
            continue
        for fn in group:
            for b in fn.blocks.values():
                if any(s.callee and s.callee.startswith(owner) for s in b.statements):
                    return False
    return True


def successor_states(state, block, env):
    targets = block.targets
    if not block.condition:
        return [(t, state) for t in targets]
    test = value(block.condition, env)
    if isinstance(test, int):
        return [(targets[0] if test else targets[1], state)]
    # Retain equality on a single runtime value read before a loop, even if
    # the tests live in separate wrappers. Never turn it into a literal CB.
    parts = block.condition.split()
    if len(parts) == 3 and parts[1] in ("==", "!="):
        x, y = atom(parts[0], env), atom(parts[2], env)
        if isinstance(y, RuntimeInput):
            x, y = y, x
        if isinstance(x, RuntimeInput) and isinstance(y, int):
            key = "guard:" + repr((x.location, y))
            known = dict(state)
            yes, no = targets if parts[1] == "==" else targets[::-1]
            if key in known:
                return [(yes if known[key] else no, state)]
            # Split only a handful of predicates. Beyond the cap, conservatively
            # visit both successors with the current facts.
            if sum(k.startswith("guard:") for k in known) < 4:
                return [
                    (t, tuple(sorted((known | {key: flag}).items())))
                    for t, flag in ((yes, True), (no, False))
                ]
    return [(t, state) for t in targets]


def atom(expr, env):
    if expr.isdecimal() or (expr.startswith("-") and expr[1:].isdecimal()):
        return int(expr)
    if expr.startswith("&"):
        obj = expr[1:]
        fields = tuple(
            (k[len(obj) + 1 :], v)
            for k, v in sorted(env.items())
            if k.startswith(obj + ".")
        )
        return fields or env.get(expr)
    if "->" in expr:
        name, field = expr.split("->", 1)
        obj = env.get(name)
        return dict(obj).get(field) if isinstance(obj, tuple) else None
    if "." in expr and expr not in env:
        owner, member = expr.rsplit(".", 1)
        obj = env.get(owner)
        if isinstance(obj, tuple):
            return dict(obj).get(member)
    return env.get(expr)


def aggregate_return(fn):
    """Recognize a direct aggregate return with named fields and no other effects."""
    if len(fn.blocks) != 1:
        return None
    statements = fn.blocks[2].statements
    if len(statements) < 2 or statements[-1].expr != "return <retval>":
        return None
    fields = {}
    for s in statements[:-1]:
        if s.callee or not s.lhs.startswith("<retval>."):
            return None
        if s.expr not in fn.params and not s.expr.isdecimal():
            return None
        fields[s.lhs[9:]] = s.expr
    return fields


@dataclass(frozen=True)
class UpperBound:
    """An unsigned value in [0, limit]. Never a known operation argument."""

    limit: int


def unsigned_min(lhs, rhs):
    known = [v for v in (lhs, rhs) if isinstance(v, int) and 0 <= v <= 0xFFFFFFFF]
    if not known:
        return None
    if len(known) == 2 or min(known) == 0:
        return min(known)
    return UpperBound(known[0])


def value(expr, env, u32=()):
    """Only fold known scalar expressions. Runtime and unsupported results are unknown."""
    # GCC widens e.g. bool acc_to_dest to the TRISC's 32-bit unsigned long.
    cast = re.fullmatch(
        r"\((?:const )?(?:long unsigned int|unsigned int|uint32_t|int|long int)\) ([\w.]+)",
        expr,
    )
    if cast:
        item = atom(cast[1], env)
        return item if isinstance(item, int) and 0 <= item <= 0x7FFFFFFF else None
    if expr.startswith("~"):
        v = atom(expr[1:], env)
        if isinstance(v, Flag):
            return int(not v)
    if expr.startswith(("MIN_EXPR <", "MAX_EXPR <")):
        pair = re.fullmatch(r"(MIN|MAX)_EXPR <([\w.]+), ([\w.]+)>", expr)
        if pair:
            x, y = atom(pair[2], env), atom(pair[3], env)
            if isinstance(x, int) and isinstance(y, int):
                return min(x, y) if pair[1] == "MIN" else max(x, y)
    parts = expr.split()
    if len(parts) == 3 and parts[1] in ARITH:
        x, y = atom(parts[0], env), atom(parts[2], env)
        if (
            parts[1] == "<"
            and isinstance(y, UpperBound)
            and isinstance(x, int)
            and x >= y.limit
        ):
            return 0
        if parts[1] in ("==", "!="):
            for limit, literal in ((x, y), (y, x)):
                if (
                    isinstance(limit, UpperBound)
                    and isinstance(literal, int)
                    and limit.limit < literal <= 0xFFFFFFFF
                ):
                    return int(parts[1] == "!=")
        if not isinstance(x, int) or not isinstance(y, int):
            if parts[1] == "+" and parts[0] in u32 and parts[2] in u32:
                # Even with wraparound a uint32_t sum cannot exceed UINT32_MAX.
                return UpperBound(0xFFFFFFFF)
            return None
        if parts[1] in {"/", "%"} and (y <= 0 or x < 0):
            return None
        # The TRISC ABI is ILP32. GCC lowers Wt - 1 to Wt + UINT32_MAX.
        if (
            parts[1] == "+"
            and parts[0] in u32
            and 0 <= x <= 0xFFFFFFFF
            and 0 <= y <= 0xFFFFFFFF
        ):
            return (x + y) & 0xFFFFFFFF
        result = int(ARITH[parts[1]](x, y))
        return result if 0 <= result <= 0x7FFFFFFF else None
    return atom(expr, env)


def live_functions(table, events, shared=()):
    """Backward slice to effectful helpers, including lambdas and the generated entry shim."""
    callers = defaultdict(set)
    relevant = {("kernel_main", 0)}
    queue = []
    for key, variants in table.items():
        for fn in variants:
            for block in fn.blocks.values():
                for s in block.statements:
                    if s.lhs in shared and key not in relevant:
                        relevant.add(key)
                        queue.append(key)
                    if not s.callee or s.callee.startswith("__builtin_"):
                        continue
                    callers[s.key].add(key)
                    name = short_name(s.callee)
                    effect = name in events or (
                        name.startswith("llk_")
                        and ("_init" in name or "_uninit" in name)
                    )
                    if (effect or s.key not in table) and key not in relevant:
                        relevant.add(key)
                        queue.append(key)
    while queue:
        for caller in callers[queue.pop()] - relevant:
            queue.append(caller)
            relevant.add(caller)
    return relevant


def source_site(at, parent, caller):
    if not at:
        return parent
    if parent and (
        (
            at.startswith(("tt_metal/hw/", "tt_metal/tt-llk/"))
            and re.search(r"\.(?:h|hpp|inl):\d+$", at)
        )
        or (caller.startswith("ckernel::") and re.search(r"\.h(?:pp)?:\d+$", at))
    ):
        return parent
    return at


def conditional_arguments(fn):
    """Keep bounded constant alternatives of GCC's ternaries up to their use.

    For example, two CBs selected by a runtime flag can each select the
    same unpacker in init and execute. Merging the IDs at the join could
    pair one branch's init with the other branch's execute. This partition
    never promotes an unknown operand to either literal.
    """
    writes = defaultdict(set)
    consumers = defaultdict(set)
    predecessors = defaultdict(set)
    for block in fn.blocks.values():
        for t in block.targets:
            predecessors[t].add(block.number)
        for s in block.statements:
            if s.lhs.startswith("iftmp."):
                writes[s.lhs].add(s.expr)
            for arg in s.args:
                if arg.startswith("iftmp."):
                    consumers[arg].add(block.number)
    active = defaultdict(list)
    for var, uses in sorted(consumers.items()):
        if len(writes[var]) != 2 or not all(x.isdecimal() for x in writes[var]):
            continue
        seen = set()
        pending = list(uses)
        while pending:
            number = pending.pop()
            if number in seen:
                continue
            seen.add(number)
            if any(s.lhs == var for s in fn.blocks[number].statements):
                continue
            if len(active[number]) < 3:
                active[number].append(var)
            pending.extend(predecessors[number])
    return dict(active)


def short_counters(fn):
    """Retain each short induction variable, including inner tiles in nested matmuls."""
    bounds = {}
    for block in fn.blocks.values():
        match = re.fullmatch(r"([A-Za-z_]\w*) (==|<=|<) ([\w.]+)", block.condition)
        if match and block.number in block.loops:
            name, op, limit = match.groups()
            if op == "==" and limit != "0":
                continue
            if limit.isdecimal() and int(limit) > 3:
                continue
            bounds[block.number] = (name, limit)
    return {
        b.number: tuple(bounds[h] for h in b.loops if h in bounds)[-8:]
        for b in fn.blocks.values()
    }


def partition(env, variables):
    for name, limit in variables:
        value = env.get(name)
        bound = atom(limit, env)
        if isinstance(bound, UpperBound):
            bound = bound.limit
        if (
            isinstance(bound, int)
            and 0 <= bound <= 3
            and isinstance(value, int)
            and 0 <= value <= 4
        ):
            yield value
        else:
            yield None


def sync_callbacks(table, contracts, live):
    """Check the compiler's thunk IDs and bodies before applying a callback contract.

    An indirect dispatch is generally a gap. An explicit synchronization contract can
    describe a source-owned member with a single known assignment. Keep each such
    assumption separately visible in the report.
    """
    result = set()
    if not contracts:
        return result
    statements = [
        s
        for group in table.values()
        for fn in group
        for b in fn.blocks.values()
        for s in b.statements
    ]
    for rule in contracts:
        accessor = (rule["accessor"], 2)
        if len(table.get(accessor, ())) != 1:
            continue
        wrapper = table[accessor][0]
        member = rule["member"]
        writes = {
            s.expr
            for s in statements
            if s.lhs.endswith(("->" + member, "." + member)) and s.expr != "0B"
        }
        if len(writes) != 1:
            continue
        label = next(iter(writes))
        if not re.fullmatch(r"_FUN@\d+", label):
            continue
        # Never infer a target from a line number or a bare, overloaded name.
        thunks = [
            k
            for k in table
            if k[0].startswith(rule["method"] + "(") and k[0].endswith("::" + label)
        ]
        if len(thunks) != 1 or thunks[0] in live:
            continue
        key = thunks[0]
        calls = []
        for _ in range(2):
            if len(table.get(key, ())) != 1:
                break
            callees = [
                s.key
                for b in table[key][0].blocks.values()
                for s in b.statements
                if s.callee
            ]
            if len(callees) != 1:
                break
            key = callees[0]
            calls.append(key)
        if (
            len(calls) != 2
            or calls[-1] != (rule["callee"], 2)
            or calls[-1] not in table
        ):
            continue
        if len(wrapper.blocks) != 1:
            continue
        selected = {}
        for stmt in wrapper.blocks[2].statements:
            if stmt.lhs:
                selected[stmt.lhs] = stmt.expr
            if (
                selected.get(stmt.callee) == "this->" + member
                and len(stmt.args) == 2
                and stmt.at.startswith(rule["source"] + ":")
            ):
                result.add((accessor, stmt.callee, stmt.at))
    return result


def leaf_callbacks(table, live):
    """Prove a direct callback parameter cannot reach an ordering event.

    The emitted template address must have one body of the right arity.
    Require a single local load of an unchanged argument, and check every
    direct call site of the wrapper. Unknown dispatch stays a coverage gap.
    """
    uses = defaultdict(set)
    candidates = defaultdict(list)
    for key, group in table.items():
        for fn in group:
            name, sep, arguments = fn.name.partition("<")
            candidates[name.rsplit("::", 1)[-1] + sep + arguments, key[1]].append(key)
            for block in fn.blocks.values():
                for s in block.statements:
                    if s.callee:
                        uses[s.key].add(s.args)
    result = {}
    for key in live:
        if key not in uses or len(table[key]) != 1:
            continue
        fn = table[key][0]
        stmts = [s for b in fn.blocks.values() for s in b.statements]
        calls = [s for s in stmts if re.fullmatch(r"\w+\.\d+_\d+", s.callee)]
        for call in calls:
            loads = [s for s in stmts if s.lhs == call.callee]
            if len(loads) != 1 or loads[0].expr not in fn.params:
                continue
            param = loads[0].expr
            if any(s.lhs == param or "&" + param in s.expr for s in stmts):
                continue
            pos = fn.params.index(param)
            targets = set()
            for args in uses[key]:
                raw = args[pos]
                resolved = candidates.get((raw, len(call.args)), ())
                if (
                    len(resolved) != 1
                    or resolved[0] in live
                    or not re.fullmatch(r"\w+<.+>", raw)
                ):
                    break
                targets.add(raw)
            else:
                result[key, call.callee, call.at] = ", ".join(sorted(targets))
    return result


def scalar_predicate(fn):
    """An in-TU leaf with a single comparison and return, such as is_first_tile(i)."""
    if len(fn.blocks) != 1:
        return None
    statements = fn.blocks[2].statements
    if len(statements) != 2:
        return None
    test, ret = statements
    if not test.lhs or ret.expr != "return " + test.lhs:
        return None
    parts = test.expr.split()
    if (
        len(parts) == 3
        and parts[1] in ("==", "!=")
        and parts[0] in fn.params
        and parts[2] == "0"
    ):
        return (fn.params.index(parts[0]), parts[1])
    return None


class Analysis:
    """Keep distinct reaching LLK states at joins. Widen changing scalars on revisits."""

    def __init__(self, table, protocol, budget=1250000, bindings=None):
        self.bindings = bindings or {}
        self.table, self.protocol = table, protocol
        self.flags = dict(protocol.arrays.get("initial_flags", {}))
        # GCC strips template arguments on a bare callback address. Recover only
        # a unique emitted definition of a known, statically named callback.
        for engine in protocol.sfpu_engines.values():
            for mapping in engine["functions"]:
                ident = mapping.get("init_callback")
                if ident:
                    names = [
                        fn.name
                        for group in table.values()
                        for fn in group
                        if short_name(fn.name) == ident
                    ]
                    if len(names) == 1 and names[0].startswith(
                        "ckernel::sfpu::" + ident + "<"
                    ):
                        protocol.callback_names[ident] = names[0]
        self.shared = {
            s["name"]
            for s in protocol.rules["shared_scalars"]
            if s["thread"] == protocol.thread and s["arch"] == protocol.arch
        }
        self.shared.update(self.flags)
        spec = protocol.rules["sentinel"]
        self.owner = spec["owner"]
        self.members = set()
        if "sentinel_enabled" in protocol.arrays and singleton_access(table, spec):
            enabled = "this->" + spec["enabled"]
            self.flags[enabled] = protocol.arrays["sentinel_enabled"]
            self.members = {"this->" + m for m in spec["operands"]} | {enabled}
        self.live = live_functions(table, protocol.names, self.shared | self.members)
        self.sync = sync_callbacks(
            table, protocol.rules.get("callback_contracts", ()), self.live
        )
        self.leaves = leaf_callbacks(table, self.live)
        self.external_reads = {
            (r["callee"], r["arity"]): r for r in protocol.rules["external_reads"]
        }
        self.contracts_used = set()
        self.external_used = set()
        self.auxiliary = {
            name
            for r in protocol.rules["auxiliary"]
            if r["thread"] == protocol.thread
            for name in r["calls"]
        }
        self.budget = budget
        self.count = 0
        self.cache = {}
        self.counters = {}
        self.choices = {}
        self.predicates = {
            k: t
            for k, v in table.items()
            if len(v) == 1 and (t := scalar_predicate(v[0])) is not None
        }
        self.aggregates = {
            k: fields
            for k, variants in table.items()
            if len(variants) == 1 and (fields := aggregate_return(variants[0]))
        }
        self.seen = set()
        self.gaps = set()
        self.end = ""

    def run(self):
        initial = tuple(sorted((k, Flag(v)) for k, v in self.flags.items()))
        states = self.walk(("kernel_main", 0), (), initial, "", (), ())
        self.protocol.finish(states, self.end)
        return {
            "analyzed_functions": len(self.seen),
            "blocks_visited": self.count,
            "event_sites": len(self.protocol.visited),
            "calls": [
                {"at": at, "llk": name} for name, at in sorted(self.protocol.visited)
            ],
            "findings": [asdict(f) for f in sorted(self.protocol.findings)],
            "unknown": [asdict(f) for f in sorted(self.protocol.unknown)],
            "gaps": sorted(self.gaps),
            "callback_contracts": sorted(self.contracts_used),
            "external_reads": sorted(self.external_used),
        }

    def walk(self, key, args, incoming, parent, enclosing, stack):
        cache_key = (key, args, incoming, parent, enclosing)
        if cache_key in self.cache:
            return self.cache[cache_key]
        if key in stack or len(stack) > 40:
            raise ValueError("recursive or very deep call at " + parent)
        if len(self.table[key]) != 1:
            raise ValueError(f"ambiguous overload {key[0]} at {parent}")
        fn = self.table[key][0]
        shared = (
            (self.shared | self.members)
            if fn.name.startswith(self.owner)
            else self.shared
        )
        if key not in self.counters:
            self.counters[key] = short_counters(fn)
            self.choices[key] = conditional_arguments(fn)
        choices = self.choices[key]
        counters = self.counters[key]
        self.seen.add(key)
        if not stack:
            self.escaped = {
                name
                for b in fn.blocks.values()
                for s in b.statements
                for name in re.findall(r"&([a-zA-Z_]\w*)", s.expr)
            }
        # Only retain direct, unaliased field assignments for by-value copies.
        members = defaultdict(set)
        addressed = set()
        for block in fn.blocks.values():
            for s in block.statements:
                if "&" in s.expr:
                    addressed.update(re.findall(r"&([\w.]+)", s.expr))
                if "." in s.lhs:
                    owner, field = s.lhs.rsplit(".", 1)
                    if field.isidentifier():
                        members[owner].add(field)
        for obj in tuple(members):
            if obj in addressed or any(a.startswith(obj + ".") for a in addressed):
                del members[obj]
        exits = set()
        queue = deque([(2, incoming, dict(zip(fn.params, args)), ())])
        values = {}
        while queue:
            bb, state, env, repeated = queue.popleft()
            if bb == 1:
                exits.add(state)
                continue
            tracked = tuple(partition(env, counters[bb]))
            if bb in choices:
                tracked += tuple(env.get(v) for v in choices[bb])
            # Back-edge witnesses only authorize optional loop hints. Keeping
            # their power set as a partition would multiply states in nested
            # loops. Coalescing paths here can conservatively drop a hint.
            mark = bb, state, tracked
            # Only constants that agree at a repeated program point survive.
            if mark in values:
                old = values[mark]
                env = {
                    k: v for k, v in env.items() if v is not None and old.get(k) == v
                }
                if env == old:
                    continue
            values[mark] = {k: v for k, v in env.items() if v is not None}
            self.count += 1
            if self.count > self.budget:
                raise ValueError("dataflow state budget exhausted")
            block = fn.blocks[bb]
            scopes = tuple(
                (loop, required and block.dominates_exit)
                for loop, required in enclosing
            )
            scopes += tuple(
                ((key, head, parent), head in block.mandatory and head in repeated)
                for head in block.loops
            )
            loops = tuple(loop for loop, _ in scopes)
            mandatory = tuple(loop for loop, required in scopes if required)
            states = {state}
            pending_min = None
            for stmt in block.statements:
                immediate, pending_min = pending_min, None
                if not stmt.callee:
                    if stmt.lhs:
                        if re.fullmatch(r"\*\.LC\d+", stmt.expr):
                            # The literal belongs to this TU, source line and
                            # temporary. A constant-pool number alone says nothing.
                            ident = self.bindings.get((stmt.at, stmt.lhs))
                            if isinstance(ident, tuple):
                                env[stmt.lhs] = ident
                                env["&" + stmt.lhs] = ident
                            else:
                                env[stmt.lhs] = (
                                    (("token_id", ident),)
                                    if ident is not None
                                    else None
                                )
                        elif stmt.expr in shared:
                            options = {dict(s).get(stmt.expr) for s in states}
                            env[stmt.lhs] = (
                                next(iter(options)) if len(options) == 1 else None
                            )
                        else:
                            if immediate and stmt.expr == "*" + immediate[0]:
                                env[stmt.lhs] = immediate[1]
                            else:
                                env[stmt.lhs] = value(stmt.expr, env, fn.u32)
                            if stmt.lhs in fn.boolean and env[stmt.lhs] in (0, 1):
                                env[stmt.lhs] = Flag(env[stmt.lhs])
                        if stmt.lhs in shared:
                            if stmt.lhs in self.flags:
                                item = env[stmt.lhs]
                                env[stmt.lhs] = Flag(item) if item in (0, 1) else None
                            states = {
                                tuple(
                                    sorted(
                                        (dict(s) | {stmt.lhs: env[stmt.lhs]}).items()
                                    )
                                )
                                for s in states
                            }
                    continue
                actual = tuple(
                    (
                        tuple((f, env.get(x + "." + f)) for f in sorted(members[x]))
                        if x in members and x not in env and "&" + x not in env
                        else atom(x, env)
                    )
                    for x in stmt.args
                )
                # std::min returns a reference. Only use an immediate load
                # from that reference. Do not propagate it across side effects.
                if (
                    stmt.callee == "std::min<long unsigned int>"
                    and len(stmt.args) == 2
                    and stmt.lhs
                    and stmt.key in self.table
                    and all(a.startswith("&") for a in stmt.args)
                ):
                    pending_min = stmt.lhs, unsigned_min(
                        *(atom(a[1:], env) for a in stmt.args)
                    )
                callee = short_name(stmt.callee)
                at = source_site(stmt.at, parent, fn.name)
                result = None
                if callee in self.protocol.names:
                    if not at:
                        self.gaps.add(f"{fn.name}: missing location for {callee}")
                    states = {
                        self.protocol.apply(
                            s,
                            stmt,
                            tuple(
                                None if isinstance(v, (RuntimeInput, UpperBound)) else v
                                for v in actual
                            ),
                            at,
                            loops,
                            mandatory,
                        )
                        for s in states
                    }
                    nested = self.protocol.follow_descriptor(stmt)
                    if nested and stmt.key not in self.live:
                        self.gaps.add(f"{at}: missing descriptor body for {callee}")
                    if not nested and callee not in self.protocol.deprecated:
                        if stmt.lhs:
                            env[stmt.lhs] = None
                        continue
                print_target = ("device_print_detail::device_print_message", 8)
                if (
                    stmt.callee == "device_print_detail::print_message"
                    and stmt.at.startswith("tt_metal/hw/inc/api/debug/device_print.h:")
                    and stmt.key not in self.table
                    and actual
                    and self.protocol.arrays.get("print_alias")
                    and len(self.table.get(print_target, ())) == 1
                ):
                    # The variadic alias uses the same symbol with a different
                    # signature. Follow its real body without treating the
                    # outgoing register words as known C++ arguments.
                    self.contracts_used.add(f"{stmt.at}: {print_target[0]}")
                    states = {
                        out
                        for s in states
                        for out in self.walk(
                            print_target, (None,) * 8, s, at, scopes, stack + (key,)
                        )
                    }
                elif stmt.key in self.live:
                    states = {
                        out
                        for s in states
                        for out in self.walk(
                            stmt.key, actual, s, at, scopes, stack + (key,)
                        )
                    }
                elif stmt.key in self.aggregates:
                    inputs = dict(zip(self.table[stmt.key][0].params, actual))
                    result = tuple(
                        (k, atom(v, inputs))
                        for k, v in self.aggregates[stmt.key].items()
                    )
                elif stmt.key in self.predicates:
                    index, op = self.predicates[stmt.key]
                    if index < len(actual) and isinstance(actual[index], int):
                        result = Flag(ARITH[op](actual[index], 0))
                elif (
                    stmt.callee.startswith("DFBBindingToken<")
                    and stmt.callee.endswith("::operator uint32_t")
                    and len(actual) == 1
                    and stmt.args[0].startswith("&")
                    and stmt.key in self.table
                ):
                    # dfb_binding_token.h. Require the emitted operator to load
                    # id_ and the passed token to be a known, unchanged value.
                    obj = env.get(stmt.args[0][1:])
                    body = self.table[stmt.key]
                    if (
                        isinstance(obj, tuple)
                        and len(body) == 1
                        and len(body[0].blocks) == 1
                        and any(
                            s.expr == "this->id_" for s in body[0].blocks[2].statements
                        )
                    ):
                        result = dict(obj).get("token_id")
                elif (
                    stmt.callee == "DataflowBuffer::DataflowBuffer"
                    and len(actual) == 2
                    and stmt.args[0].startswith("&")
                    and stmt.key in self.table
                ):
                    # Legacy logical-ID overload. Require the assignment in this TU.
                    functions_for_key = self.table[stmt.key]
                    fn_ctor = functions_for_key[0]
                    if (
                        len(functions_for_key) == 1
                        and fn_ctor.params == ("this", "logical_dfb_id")
                        and any(
                            s.lhs == "this->logical_dfb_id_"
                            and s.expr == "logical_dfb_id"
                            for s in fn_ctor.blocks[2].statements
                        )
                        and isinstance(actual[1], int)
                    ):
                        env[stmt.args[0]] = (("logical_dfb_id_", actual[1]),)
                    else:
                        env[stmt.args[0]] = None
                elif (
                    stmt.callee.startswith("DataflowBuffer::DataflowBuffer<")
                    and len(actual) == 2
                    and stmt.args[0].startswith("&")
                    and stmt.key in self.table
                ):
                    # A constant-pool label in the CFG is not a logical buffer ID.
                    binding = self.bindings.get((stmt.at, stmt.callee, *stmt.args))
                    if isinstance(actual[1], tuple):
                        binding = dict(actual[1]).get("token_id", binding)
                    env[stmt.args[0]] = (
                        (("logical_dfb_id_", binding),) if binding is not None else None
                    )
                elif (
                    stmt.callee == "DataflowBuffer::get_id"
                    and len(actual) == 1
                    and stmt.key in self.table
                    and isinstance(actual[0], tuple)
                ):
                    result = dict(actual[0]).get("logical_dfb_id_")
                elif callee in DESCRIPTOR_CALLS and actual:
                    result = lookup(
                        self.protocol.arrays, DESCRIPTOR_CALLS[callee], actual[0]
                    )
                elif (
                    stmt.callee == "CircularBuffer::CircularBuffer" and len(actual) == 2
                ):
                    env[stmt.args[0]] = actual[1]
                elif stmt.callee == "CircularBuffer::get_cb_id" and len(actual) == 1:
                    result = actual[0]
                elif (
                    callee.startswith("llk_")
                    and callee not in self.auxiliary
                    and ("_init" in callee or "_uninit" in callee)
                ):
                    self.gaps.add(f"{at}: unmodeled {callee}")
                elif (key, stmt.callee, stmt.at) in self.leaves:
                    target = self.leaves[key, stmt.callee, stmt.at]
                    self.contracts_used.add(f"{stmt.at}: {target}")
                elif (
                    stmt.key not in self.table
                    and stmt.key in self.external_reads
                    and stmt.at.startswith(
                        self.external_reads[stmt.key]["caller"] + ":"
                    )
                ):
                    self.external_used.add(f"{stmt.at}: {stmt.callee}")
                elif (key, stmt.callee, stmt.at) in self.sync:
                    self.contracts_used.add(f"{stmt.at}: {key[0]}")
                elif (
                    stmt.key not in self.table
                    and callee not in self.protocol.deprecated
                    and callee not in {"memcpy", "memmove", "memset"}
                    and not callee.startswith(("__builtin_", "__atomic_"))
                ):
                    self.gaps.add(f"{at}: unresolved call {stmt.callee}")
                if stmt.lhs:
                    if (
                        not stack
                        and not block.loops
                        and callee in ("get_arg_val", "get_common_arg_val")
                        and stmt.callee.startswith(callee + "<")
                        and stmt.lhs not in self.escaped
                    ):
                        result = RuntimeInput((bb, stmt.lhs, stmt.at))
                    env[stmt.lhs] = result
            if not stack and 1 in block.targets:
                self.end = block.end
            for next_state in states:
                for target, refined in successor_states(next_state, block, env):
                    # Keep a separate first iteration. Two calls to a one-trip
                    # helper can have identical input state and source location.
                    # Neither call establishes a repeated init within that loop.
                    crossed = ()
                    if target != 1:
                        crossed = tuple(
                            h
                            for h in fn.blocks[target].loops
                            if h in repeated or (h == target and h in block.loops)
                        )
                    next_env = env.copy()
                    # SFPI spells some single-trip induction tests as i == 0.
                    # The true edge establishes that exact value, even if the
                    # incoming lower bound was supplied by the caller.
                    if (
                        block.condition.endswith(" == 0")
                        and target == block.targets[0]
                        and len(set(block.targets)) == 2
                    ):
                        var = block.condition[:-5]
                        if (var, "0") in counters[bb] and var not in self.escaped:
                            next_env[var] = 0
                    # For unsigned i < end the body cannot use UINT32_MAX.
                    # This matters for first-use guards with ~0u as a sentinel.
                    if (
                        " < " in block.condition
                        and target == block.targets[0]
                        and len(set(block.targets)) == 2
                    ):
                        var, rhs = block.condition.split(" < ", 1)
                        bound = atom(rhs, env)
                        if isinstance(bound, UpperBound):
                            bound = bound.limit
                        if (
                            var in fn.u32
                            and var not in addressed
                            and not isinstance(env.get(var), int)
                            and isinstance(bound, int)
                            and 0 < bound <= 0xFFFFFFFF
                        ):
                            next_env[var] = UpperBound(bound - 1)
                    queue.append((target, refined, next_env, crossed))
        self.cache[cache_key] = exits
        return exits


def analyze_text(text, rules, arch, thread, arrays, original=""):
    proto = Protocol(rules, arch, thread, arrays)
    return Analysis(functions(text), proto, bindings=binding_ids(original)).run()


def unit_inputs(group, arch, i):
    """Require a descriptor and validate compiler identity metadata if captured."""
    path = group / "chlkc_descriptors.h"
    arrays = descriptors(path)
    if not arrays:
        raise ValueError("missing or unreadable chlkc_descriptors.h")
    unit = group / f"trisc{i}"
    metadata = unit / "argv.json"
    if metadata.is_file():
        argv = json.loads(metadata.read_text(encoding="utf-8"))
        family = {"bh": "BLACKHOLE", "wh": "WORMHOLE"}[arch]
        required = [
            f"-DARCH_{family}",
            f"-DUCK_CHLKC_{THREADS[i]}",
            f"-DCOMPILE_FOR_TRISC={i}",
            f"-mcpu=tt-{arch}-tensix",
        ]
        prefixes = ("-DARCH_", "-DUCK_CHLKC_", "-DCOMPILE_FOR_TRISC=", "-mcpu=")
        if (
            not isinstance(argv, list)
            or not all(isinstance(x, str) for x in argv)
            or sorted(x for x in argv if x.startswith(prefixes)) != sorted(required)
        ):
            raise ValueError(f"inconsistent compiler arguments for {arch} trisc{i}")
    cfg = (unit / "sfpi.cfg").read_text(encoding="utf-8")
    pp = unit / "trisck.ii"
    sentinel = "ckernel::SentinelCore::" in cfg
    prints = "device_print_detail::print_message" in cfg
    if pp.is_file() and (" = ~" in cfg or sentinel or prints):
        preprocessed = pp.read_text(encoding="utf-8", errors="replace")
        if prints and print_alias(cfg, preprocessed):
            arrays["print_alias"] = True
        if " = ~" in cfg:
            flags = startup_flags(cfg, preprocessed)
            if flags:
                arrays["initial_flags"] = flags
        if sentinel:
            enabled = sentinel_default(preprocessed)
            if enabled is not None:
                arrays["sentinel_enabled"] = enabled
    return cfg, arrays


def analyze_tree(root, rules):
    """A root contains bh/ and/or wh/, then one subdirectory per kernel configuration."""
    records = []
    for arch in ("bh", "wh"):
        for directory in sorted((root / arch).glob("*")):
            if not directory.is_dir():
                continue
            for i, thread in enumerate(THREADS):
                result = dict(arch=arch, kernel=directory.name, thread=thread)
                try:
                    dump, arrays = unit_inputs(directory, arch, i)
                    original = directory / f"trisc{i}" / "sfpi.original"
                    source = ""
                    if (
                        "*.LC" in dump
                        or "DataflowBuffer::DataflowBuffer<" in dump
                        or "DFBBindingToken<" in dump
                    ) and original.is_file():
                        source = original_bindings(original.read_text(encoding="utf-8"))
                    result.update(
                        analyze_text(dump, rules, arch, thread, arrays, source)
                    )
                except (OSError, ValueError) as exc:
                    result["error"] = str(exc)
                records.append(result)
    if not records:
        raise ValueError(f"no configurations under {root}/{{bh,wh}}")
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path, nargs="?")
    ap.add_argument("--rules", type=Path, default=RULES)
    ap.add_argument(
        "--sanitizer",
        type=Path,
        help="tt_metal/tt-llk/tools/include/sanitizer/operation.h",
    )
    ap.add_argument("--json", type=Path, help="write a per-unit report")
    args = ap.parse_args()
    start = perf_counter()
    rules = load_rules(args.rules)
    if args.sanitizer:
        uncovered = check_sanitizer(rules, args.sanitizer.read_text(encoding="utf-8"))
        mapped = sum(r["sanitizer"] is not None for r in rules["operations"])
        print(
            f"Sanitizer consistency: {mapped} mapped operations, uncovered operations: {uncovered}"
        )
    if not args.directory:
        if not args.sanitizer:
            ap.error("provide a directory or --sanitizer")
        return 0
    results = analyze_tree(args.directory, rules)
    failures = sum("error" in r for r in results)
    summary = dict(
        units=len(results),
        failed=failures,
        seconds=round(perf_counter() - start, 4),
        by_rule=dict(
            Counter(f["rule"] for r in results for f in r.get("findings", []))
        ),
        unknown=sum(len(r.get("unknown", [])) for r in results),
        gaps=sum(len(r.get("gaps", [])) for r in results),
    )
    print(json.dumps(summary, sort_keys=True))
    if args.json:
        args.json.write_text(
            json.dumps({"summary": summary, "units": results}, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        for u in results:
            if "error" in u:
                print(u["arch"], u["kernel"], u["thread"], u["error"], file=sys.stderr)
            for gap in u.get("gaps", []):
                print(
                    u["arch"],
                    u["kernel"],
                    u["thread"],
                    "incomplete",
                    gap,
                    file=sys.stderr,
                )
            for item in u.get("findings", []) + u.get("unknown", []):
                print(
                    u["arch"],
                    u["kernel"],
                    u["thread"],
                    item["at"],
                    item["rule"],
                    item["message"],
                    item["prior"],
                )
    return 2 if failures or summary["gaps"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
