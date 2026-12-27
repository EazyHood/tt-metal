# SPDX-FileCopyrightText: © 2026 EazyHood
#
# SPDX-License-Identifier: Apache-2.0

"""Data-driven LLK events for one compiled Tensix thread."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from sfpi_cfg import lookup, short_name, templates

RULES = Path(__file__).with_name("rules.json")
THREADS = ("UNPACK", "MATH", "PACK")
EXU = {"Unpack": "UNPACK", "Fpu": "MATH", "Pack": "PACK", "Sfpu": "MATH"}


def load_rules(path=RULES):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["schema"] != 1:
        raise ValueError("unsupported rules version")
    if data.get("invalidated_by") != "init in the same slot or matching reset":
        raise ValueError("unsupported invalidation policy")
    seen = set()
    operations = {r["id"]: r for r in data["operations"]}
    if len(operations) != len(data["operations"]):
        raise ValueError("duplicate operation identifier")
    for r in data["operations"]:
        for other in r.get("accept_reset_of", []):
            if (
                other not in operations
                or operations[other]["slot"] != r["slot"]
                or not r.get("reset")
            ):
                raise ValueError("invalid shared reset for " + r["id"])
        if r.get("teardown_prefix"):
            target = operations.get(r.get("restores"))
            if (
                not target
                or target["init"] != r["teardown_prefix"]
                or target["slot"] != r["slot"]
                or not r.get("requires_reset")
            ):
                raise ValueError("invalid teardown sequence for " + r["id"])
        for call, form in r.get("forms", {}).items():
            if (
                call not in r.get("init_aliases", []) + r["execute"]
                or not form.get("source")
                or form.get("arch") not in ("wh", "bh")
                or not form.get("template")
            ):
                raise ValueError("invalid entry adapter for " + r["id"])
        for call, spec in r.get("also_accept", {}).items():
            if (
                call not in r["execute"]
                or not spec["source"]
                or any(
                    operation not in operations
                    or operations[operation]["slot"] != r["slot"]
                    for operation in spec["after"]
                )
            ):
                raise ValueError("invalid alternate operation for " + r["id"])
        if set(r["match"]) & set(r.get("unchecked_fields", [])):
            raise ValueError("both matched and unchecked fields in " + r["id"])
        for extra in r.get("extra_threads", []):
            if (
                r["sanitizer"]
                or extra not in THREADS
                or not r.get("reference")
                or extra == r["thread"]
            ):
                raise ValueError("invalid cross-thread specialization for " + r["id"])
        if not r["source"] or EXU.get(r["slot"]) != r["thread"]:
            raise ValueError(f"invalid rule source/thread for {r['id']}")
        if r.get("requires_reset") or r.get("requires_reset_if"):
            if not r.get("reset"):
                raise ValueError(f"missing reset in {r['id']}")
        for name in [
            r["init"],
            *r.get("init_aliases", []),
            *r["execute"],
            *([r["reset"]] if r.get("reset") else []),
            *r.get("reset_aliases", []),
        ]:
            for arch in ([r["arch"]] if r.get("arch") else ["bh", "wh"]):
                key = (arch, r["thread"], name)
                if key in seen:
                    raise ValueError(f"ambiguous LLK event {name}")
                seen.add(key)
        for binding in r["match"].values():
            if len(binding) not in (2, 3) or not all(
                re.fullmatch(r"[at]\d+", p) for p in binding[:2]
            ):
                raise ValueError(f"bad parameter binding in {r['id']}")
    sfpu = data["sfpu"]
    for record in sfpu.get("preserves", []):
        if (
            record["thread"] not in THREADS
            or not record["source"]
            or not record["reason"]
            or record["keeps"] == record["mode"]
            and not record.get("previous_callback")
        ):
            raise ValueError("invalid SFPU preservation rule")
    for engine in (sfpu, sfpu["binary"], sfpu["ternary"]):
        for spec in engine["functions"]:
            for key in ("internal_use", "common_setup"):
                if key in spec and (
                    not spec[key].get("source") or not spec[key].get("reason")
                ):
                    raise ValueError("missing evidence for " + spec["target"])
    return data


def check_sanitizer(data, header):
    """Compare operation, execution unit, hoistability and fields with operation.h."""
    model = re.sub(r"//[^\n]*|/\*.*?\*/", "", header, flags=re.S)
    ops = re.findall(
        r"struct\s+(Operation\w*)\s*:\s*Operation\s*<\s*Exu::(\w+),\s*Hoistable::(\w+)\s*>\s*\{(.*?)\n\};",
        model,
        re.S,
    )
    definitions = {
        name: (unit, h == "Yes", set(re.findall(r"struct\s+(\w+)\s*:\s*Field<", body)))
        for name, unit, h, body in ops
    }
    # A definition alone does not register an operation with an execution unit.
    lists = {
        unit: [op.strip() for op in body.split(",") if op.strip()]
        for unit, body in re.findall(
            r"using\s+(\w+)Operations\s*=\s*OperationList\s*<(.*?)>\s*;", model, re.S
        )
    }
    dispatch = dict(
        re.findall(
            r"struct\s+ExuOperations\s*<\s*Exu::(\w+)\s*>\s*\{\s*using\s+type\s*=\s*(\w+)Operations\s*;",
            model,
        )
    )
    for rule in data["operations"]:
        name = rule["sanitizer"]
        if name is None:
            if (
                not rule.get("scope")
                or rule["hoist"]
                or set(rule["match"]) != set(rule.get("static_fields", []))
            ):
                raise ValueError("unverified sanitizer binding for " + rule["id"])
            continue
        if name not in definitions:
            raise ValueError("missing sanitizer operation " + name)
        unit, hoist, fields = definitions[name]
        members = [u for u, ops in lists.items() for x in ops if x == name]
        if members != [unit] or dispatch.get(unit) != unit:
            raise ValueError("sanitizer registration disagreement: " + name)
        if (
            unit != rule["slot"]
            or EXU.get(unit) != rule["thread"]
            or hoist != rule["hoist"]
        ):
            raise ValueError("sanitizer unit/hoist disagreement: " + name)
        declared = rule["match"].keys() | set(rule.get("unchecked_fields", []))
        if declared != fields:
            raise ValueError(
                f"sanitizer fields changed in {name}: {sorted(declared ^ fields)}"
            )
    return sorted(set(definitions) - {r["sanitizer"] for r in data["operations"]})


@dataclass(frozen=True)
class Config:
    operation: str
    values: tuple
    site: str
    reset: str = ""
    signature: tuple = ()
    checked: tuple = ()


@dataclass(frozen=True)
class Format:
    value: tuple
    site: str


@dataclass(frozen=True, order=True)
class Finding:
    rule: str
    severity: str
    at: str
    prior: str
    message: str


@dataclass(frozen=True)
class Descriptor:
    """An explicit LLK memory descriptor, never a circular-buffer index."""

    format: str | None


def templ(value):
    if "LLKMemDescriptor{" in value:
        match = re.search(r"LLKMemDescriptor\{(?:\w+::)*DataFormat::(\w+)[,}]", value)
        return Descriptor(match[1] if match else None)
    value = value.rsplit("::", 1)[-1]
    if value in ("true", "false"):
        return int(value == "true")
    if re.fullmatch(r"-?[0-9]+", value):
        return int(value)
    return value if re.fullmatch(r"[A-Za-z_]\w*", value) else None


def fields(rule, args, params, execute, name, arch):
    result = {}
    for field, binding in rule["match"].items():
        source = binding[int(execute)]
        when = rule.get("when", {}).get(field)
        if when:
            if arch != when["arch"]:
                continue
            if execute:
                source = when["execute"][name]
        values = args if source[0] == "a" else params
        index = int(source[1:])
        result[field] = (
            values[index]
            if index < len(values)
            else (binding[2] if len(binding) == 3 else None)
        )
    for norm in rule.get("normalize", []):
        key, except_value = norm["unless"]
        if result[key] is None:
            result[norm["field"]] = None
        elif result[key] != except_value:
            result[norm["field"]] = norm["value"]
    for norm in rule.get("classify", []):
        field = norm["field"]
        if result[field] is not None:
            result[field] = (
                norm["then"] if result[field] == norm["equals"] else norm["otherwise"]
            )
    return result


def reset_for(rule, values):
    if "requires_reset_if" in rule:
        field, op, value = rule["requires_reset_if"]
        if op != "!=":
            raise ValueError("unsupported reset condition " + op)
        if values[field] is not None and values[field] != value:
            return rule["reset"]
    return rule["reset"] if rule.get("requires_reset") else ""


def descriptor_args(spec, action, params, args):
    descriptors = [p for p in params if isinstance(p, Descriptor)]
    if not descriptors:
        return params, args
    if not spec:
        raise ValueError("unmodeled memory descriptor overload")
    plain = tuple(p for p in params if not isinstance(p, Descriptor))
    plain = plain[spec.get("drop", 0) :]
    if "truncate" in spec:
        plain = plain[: spec["truncate"]]
    result = [None] * spec.get(action + "_prefix", 0) + list(args)
    for position, source in spec.get(action, {}).items():
        pos = int(position)
        if pos >= len(result):
            result.extend([None] * (1 + pos - len(result)))
        result[pos] = descriptors[source] if source < len(descriptors) else None
    return plain, tuple(result)


def route_input(rule, slot, values):
    route = rule.get("route_input")
    if not route or slot != route["from"]:
        return slot
    uncertain = False
    for clause in route["if_any"]:
        tests = []
        for field, (op, expected) in clause.items():
            current = values[field]
            if op not in ("==", "!="):
                raise ValueError("invalid input routing predicate")
            tests.append(
                None if current is None else (current == expected) == (op == "==")
            )
        if False not in tests:
            if None not in tests:
                return route["to"]
            uncertain = True
    return None if uncertain else slot


class Protocol:
    def __init__(self, rules, arch, thread, arrays):
        self.arch, self.thread, self.arrays = arch, thread, arrays
        self.rules = rules
        self.updates = {
            r["call"]: r for r in rules["state_updates"] if r["thread"] == thread
        }
        self.reset_level = {
            r["id"]: r.get("reset_severity", "error") for r in rules["operations"]
        }
        self.events = {}
        self.teardown = {
            r["id"]: r["teardown_prefix"]
            for r in rules["operations"]
            if "teardown_prefix" in r
        }
        self.deprecated = {name: r for r in rules["deprecated"] for name in r["calls"]}
        self.sfpu = rules["sfpu"]
        self.callback_names = {}
        self.sfpu_engines = {
            "unary": self.sfpu,
            "binary": self.sfpu["binary"],
            "ternary": self.sfpu["ternary"],
        }
        for r in rules["operations"]:
            if (
                thread not in (r["thread"], *r.get("extra_threads", []))
                or r.get("arch", arch) != arch
            ):
                continue

            def on_target(name):
                return r.get("forms", {}).get(name, {}).get("arch", arch) == arch

            for name in filter(on_target, [r["init"], *r.get("init_aliases", [])]):
                self.events[name] = ("init", r)
            for name in filter(on_target, r["execute"]):
                self.events[name] = ("execute", r)
            if r.get("reset"):
                for name in [r["reset"], *r.get("reset_aliases", [])]:
                    self.events[name] = ("reset", r)
        self.names = self.events.keys() | self.updates.keys() | self.deprecated.keys()
        if self.sfpu["thread"] == thread or thread in self.sfpu["extra_threads"]:
            for family in self.sfpu_engines.values():
                self.names.update([family["init"], family["execute"]])
        self.findings, self.unknown, self.visited = set(), set(), set()
        self.changes, self.repeated = {}, set()

    def report(self, rule, at, prior, message, severity="error"):
        finding = Finding(rule, severity, at, prior, message)
        (self.unknown if severity == "unknown" else self.findings).add(finding)

    def visit(self, loops, slot, config):
        for loop in loops:
            self.changes.setdefault((loop, slot), set()).add(config)

    def finish(self, states, end):
        for s in states:
            for cfg in dict(s).values():
                if isinstance(cfg, Config) and cfg.reset:
                    self.report(
                        "missing-uninit",
                        end or cfg.site,
                        cfg.site,
                        f"{cfg.operation} needs {cfg.reset} before exit",
                        self.reset_level[cfg.operation],
                    )
        for key, cfg in self.repeated:
            if self.changes[key] == {cfg}:
                self.report(
                    "loop-invariant-init",
                    cfg.site,
                    cfg.site,
                    f"{cfg.operation} is configured identically on a loop back edge",
                    "warning",
                )

    def format_for(self, slot, cb):
        if isinstance(cb, Descriptor):
            return ("descriptor", cb.format)
        keys = (
            ("pack_src_format", "pack_dst_format")
            if slot == "out"
            else ("unpack_src_format", "unpack_dst_format")
        )
        return tuple(lookup(self.arrays, k, cb) for k in keys)

    def check_format(self, state, slot, cb, at):
        prior = state.get(slot)
        expected = self.format_for(slot, cb)
        if (
            not prior
            or None in expected
            or None in prior.value
            or (prior.value[0] == "descriptor") != (expected[0] == "descriptor")
        ):
            self.report(
                "unknown-format",
                at,
                prior.site if prior else "",
                f"unknown format for {slot}",
                "unknown",
            )
        elif prior.value != expected:
            self.report(
                "format-mismatch",
                at,
                prior.site,
                f"{slot}: configured {prior.value}, CB {cb} needs {expected}",
            )

    def update(self, state, name, params, args, site, loops):
        rule = self.updates[name]
        effect = rule["by_arity"].get(str(len(args)))
        if (
            not args
            and "descriptor" in rule
            and any(isinstance(v, Descriptor) for v in params)
        ):
            effect = rule["descriptor"]["slots"]
            args = params
            if any(
                i >= len(params) or not isinstance(params[i], Descriptor)
                for i in effect.values()
            ):
                raise ValueError("unexpected descriptor list at " + name)
        if effect is None:
            raise ValueError(f"unsupported {name} arity {len(args)}")
        if (
            len(args) == 2
            and rule.get("conditional_pair")
            and not isinstance(args[0], Descriptor)
        ):
            old, new = (self.format_for("out", x)[1] for x in args)
            if old is None or new is None:
                self.report(
                    "unknown-format",
                    site,
                    "",
                    "conditional reconfiguration is unresolved",
                    "unknown",
                )
                state["out"] = Format((None, None), site)
                state.pop("stride", None)
                return
            if old == new:
                return
        # Configure updates hardware operand state. Keep the operation state
        # separate, just as the sanitizer does, and flag a late first configure.
        setup = rule.get("first_before")
        if setup and setup in state and not state.keys() & effect.keys():
            self.report(
                "late-configure",
                site,
                state[setup].site,
                f"first {name} follows {state[setup].operation} init",
                "warning",
            )
        for slot, index in effect.items():
            if (
                len(args) == rule.get("conditional_inputs")
                and len(params) > 1
                and params[1] == "IGNORE"
            ):
                old, new = args[index - 1], args[index]
                if old is not None and old == new:
                    continue
                geometry = ("unpack_tile_face_r_dim", "unpack_tile_num_faces")
                before = self.format_for(slot, old) + tuple(
                    lookup(self.arrays, k, old) for k in geometry
                )
                after = self.format_for(slot, new) + tuple(
                    lookup(self.arrays, k, new) for k in geometry
                )
                if not any(
                    x != y and x is not None and y is not None
                    for x, y in zip(before, after)
                ):
                    if None not in before and None not in after:
                        continue
                    self.report(
                        "unknown-format",
                        site,
                        "",
                        f"unresolved conditional reconfiguration of {slot}",
                        "unknown",
                    )
                    state[slot] = Format((None, None), site)
                    continue
            state[slot] = Format(self.format_for(slot, args[index]), site)
        if name == self.rules["stride"]["reset_by"] and "stride" in state:
            init, _ = state["stride"]
            state["stride"] = (init, site)
        for loop in loops:
            for slot in ("Unpack", "Pack", "Fpu", "Sfpu"):
                self.changes.setdefault((loop, slot), set()).add(None)

    def set_stride(self, state, name, params, args, site):
        r = self.rules["stride"]
        if name != r["init"] or self.thread != r["thread"] or self.arch != r["arch"]:
            return
        state.pop("stride", None)
        if not params or params[0] != r["mode"]:
            return
        if len(args) <= max(r["input"], r["output"]):
            raise ValueError("missing tilize operand")
        src = lookup(self.arrays, "unpack_src_format", args[r["input"]])
        width = lookup(self.arrays, "pack_tile_c_dim", args[r["output"]])
        if src is None or width is None:
            self.report(
                "unknown-stride",
                site,
                "",
                "input format or output tile width is unknown",
                "unknown",
            )
        elif src not in r["skip_formats"] and width == r["width"]:
            state["stride"] = (site, None)

    def follow_descriptor(self, stmt):
        rule = self.updates.get(short_name(stmt.callee), {})
        return (
            not stmt.args
            and rule.get("descriptor", {}).get("follow_body")
            and any(isinstance(templ(v), Descriptor) for v in templates(stmt.callee))
        )

    def sfpu_slot(self, mode):
        return (
            self.sfpu.get("independent_slots", {})
            .get(mode, {})
            .get("slot", self.sfpu["slot"])
        )

    @staticmethod
    def callback_matches(callback, spec, prefix=""):
        if short_name(callback) != spec[prefix + "callback"]:
            return False
        selectors = spec.get(prefix + "selectors")
        if not selectors:
            return True
        args = templates(callback)
        return len(args) > 1 and templ(args[1]) in selectors

    def preserve_sfpu(self, state, mode, callback):
        # Carry at most one explicitly compatible predecessor. An unrelated
        # initializer always discards it, including statistics operations.
        prior = state.get(self.sfpu["slot"])
        state.pop("compatible_sfpu", None)
        if not prior:
            return
        for spec in self.sfpu.get("preserves", ()):
            if (
                mode != spec["mode"]
                or prior.operation != spec["keeps"]
                or self.thread != spec["thread"]
                or not self.callback_matches(callback, spec)
            ):
                continue
            if "previous_callback" in spec and (
                len(prior.signature) != 2
                or not isinstance(prior.signature[1], str)
                or not self.callback_matches(prior.signature[1], spec, "previous_")
            ):
                continue
            state["compatible_sfpu"] = prior
            break

    @staticmethod
    def common_setup(prior, spec, args):
        if (
            not spec
            or not prior
            or len(prior.signature) != 2
            or prior.signature[0] not in ("unary", "binary", "ternary")
            or prior.operation == "?"
        ):
            return False
        if "after" in spec and prior.operation not in spec["after"]:
            return False
        if "family" in spec and spec["family"] != prior.signature[0]:
            return False
        if "callback" in spec and spec["callback"] != prior.signature[1]:
            return False
        k = spec.get("parameter")
        return k is None or (k < len(args) and args[k] in spec["values"])

    def sfpu_event(self, state, name, params, raw, at, loops, origin):
        family, entry = next(
            (family, entry)
            for family, entry in self.sfpu_engines.items()
            if name in (entry["init"], entry["execute"])
        )
        if name == entry["init"]:
            mode = params[0] if params else None
            slot = self.sfpu_slot(mode)
            target = raw[0] if raw else ""
            callback = self.callback_names.get(target, target)
            if slot == self.sfpu["slot"]:
                self.preserve_sfpu(state, mode, callback)
            state[slot] = Config(mode or "?", (), at, signature=(family, callback))
            self.visit(loops, slot, state[slot])
            return
        target = short_name(raw[0]) if raw else ""
        match = next(
            (
                x
                for x in entry["functions"]
                if x["target"] == target
                and x.get("arch", self.arch) == self.arch
                and ("site" not in x or at.startswith(x["site"] + ":"))
            ),
            None,
        )
        if match and match.get("no_init"):
            return
        mode = match["mode"] if match else None
        actual = tuple(map(templ, templates(raw[0]))) if raw else ()
        if match and "mode_by_index" in match:
            index, choices = match["mode_by_index"]
            mode = choices.get(str(actual[index])) if index < len(actual) else None
        if (
            match
            and "internal_use" in match
            and any(
                origin.startswith(src + ":") for src in match["internal_use"]["origins"]
            )
        ):
            return
        prior = state.get(self.sfpu_slot(mode))
        alt = state.get("compatible_sfpu")
        if (
            alt
            and alt.operation == mode
            and alt.signature
            and alt.signature[0] == family
            and (
                not prior
                or prior.operation != mode
                or not prior.signature
                or prior.signature[0] != family
            )
        ):
            prior = alt
        if match and self.common_setup(prior, match.get("common_setup"), actual):
            return
        if not mode or (prior and prior.operation == "?"):
            self.report(
                "unknown-sfpu",
                at,
                prior.site if prior else "",
                f"unknown SFPU target or mode {target}",
                "unknown",
            )
        elif not prior:
            self.report("missing-init", at, "", f"no SFPU init for {mode}")
        elif prior.operation != mode or prior.signature[0] != family:
            self.report(
                "intervening-init",
                at,
                prior.site,
                f"{family}/{mode} follows SFPU {prior.signature[0] if prior.signature else 'statistics'}/{prior.operation}",
            )
        elif "compare" in match or match.get("check_callback"):
            callback = prior.signature[1]
            init = tuple(map(templ, templates(callback)))
            if short_name(callback) != match["init_callback"]:
                self.report(
                    "unknown-sfpu",
                    at,
                    prior.site,
                    f"cannot bind {callback} to {target}",
                    "unknown",
                )
                return
            for field, (i, j) in match.get("compare", {}).items():
                left = init[i] if i < len(init) else None
                right = actual[j] if j < len(actual) else None
                if left is None or right is None:
                    self.report(
                        "unknown-sfpu",
                        at,
                        prior.site,
                        f"{target} {field} is unknown",
                        "unknown",
                    )
                elif left != right:
                    self.report(
                        "argument-mismatch",
                        at,
                        prior.site,
                        f"{target} {field}: {left} -> {right}",
                    )
        elif "selector" in match:
            callback = prior.signature[1]
            specialization = tuple(map(templ, templates(callback)))
            if (
                short_name(callback) != match["init_callback"]
                or len(specialization) < 2
                or specialization[1] is None
            ):
                self.report(
                    "unknown-sfpu",
                    at,
                    prior.site,
                    f"cannot resolve selector of {callback} for {target}",
                    "unknown",
                )
            elif specialization[1] != match["selector"]:
                self.report(
                    "argument-mismatch",
                    at,
                    prior.site,
                    f"{target} follows selector {specialization[1]}",
                )

    def apply(self, frozen, stmt, args, site, loops, mandatory):
        state = dict(frozen)
        name = short_name(stmt.callee)
        params = tuple(map(templ, templates(stmt.callee)))
        if name in self.deprecated:
            rule = self.deprecated[name]
            if (
                stmt.callee.partition("<")[0].partition("@")[0] != "ckernel::" + name
                or ("arity" in rule and len(args) != rule["arity"])
                or (rule.get("non_template") and "<" in stmt.callee)
            ):
                return frozen
            self.report(
                rule.get("kind", "deprecated-init"),
                site,
                "",
                f"{name}: use {rule['replacement']}",
                rule.get("severity", "error"),
            )
        self.visited.add((name, site))
        if name in self.deprecated:
            return frozen
        elif name in self.updates:
            self.update(state, name, params, args, site, loops)
        elif name in self.events:
            action, rule = self.events[name]
            self.operation(
                state, action, rule, name, params, args, site, loops, mandatory
            )
        else:
            self.sfpu_event(state, name, params, stmt.args, site, loops, stmt.at)
        return tuple(sorted(state.items()))

    def operation(
        self, state, action, rule, name, params, args, site, loops, mandatory
    ):
        slot, op = rule["slot"], rule["id"]
        previous = state.get(slot)
        if slot == self.sfpu["slot"]:
            compatible = state.get("compatible_sfpu")
            if action == "init":
                state.pop("compatible_sfpu", None)
            elif compatible and compatible.operation == op:
                previous = compatible
        # A few public teardown wrappers restore a normal operation just
        # before the LLK uninit. The uninit is still required on every path.
        pending = state.pop("pending_" + slot, None)
        if pending:
            if action == "reset" and pending.operation == op:
                previous = pending
            else:
                self.report(
                    "missing-uninit",
                    site,
                    pending.site,
                    f"expected {pending.reset} before {name}",
                    self.reset_level[pending.operation],
                )
        if action == "reset":
            if not previous or previous.operation not in (
                op,
                *rule.get("accept_reset_of", []),
            ):
                self.report(
                    "missing-init" if not previous else "intervening-init",
                    site,
                    previous.site if previous else "",
                    f"{name} requires an active {rule['init']}",
                )
                return
            for field, (binding, fallback) in rule.get("reset_match", {}).items():
                index = int(binding[1:])
                after = params[index] if index < len(params) else fallback
                before = dict(previous.values)[field]
                if before is None or after is None:
                    self.report(
                        "unknown-argument",
                        site,
                        previous.site,
                        f"cannot compare {field} at {name}",
                        "unknown",
                    )
                elif before != after:
                    self.report(
                        "argument-mismatch",
                        site,
                        previous.site,
                        f"{field}: {before} -> {after} at {name}",
                    )
                    return
            del state[slot]
            if "restores" in rule:
                state[slot] = Config(rule["restores"], (), site)
            if slot == self.rules["stride"]["slot"]:
                state.pop("stride", None)
            self.visit(loops, slot, None)
            return

        form = rule.get("forms", {}).get(name, {})
        if form:
            # Optional LLK entry points can reorder, drop or specialize fields.
            def select(x):
                if isinstance(x, str) and re.fullmatch(r"t\d+", x):
                    i = int(x[1:])
                    return params[i] if i < len(params) else None
                return x

            params = tuple(map(select, form["template"]))
        params, args = descriptor_args(rule.get("descriptor"), action, params, args)
        values = fields(rule, args, params, action == "execute", name, self.arch)
        if action == "init":
            if (
                previous
                and previous.reset
                and (
                    previous.operation != op
                    or any(
                        dict(previous.values)[field] != values[field]
                        for field in rule.get("reset_match", {})
                    )
                )
            ):
                if self.teardown.get(previous.operation) == name:
                    state["pending_" + slot] = previous
                else:
                    self.report(
                        "missing-uninit",
                        site,
                        previous.site,
                        f"expected {previous.reset} before {name}",
                        self.reset_level[previous.operation],
                    )
            checked = []
            for target, index in rule.get("inputs", {}).items():
                target = route_input(rule, target, values)
                if target is None:
                    self.report(
                        "unknown-format",
                        site,
                        "",
                        "unresolved unpacker selection",
                        "unknown",
                    )
                    continue
                cb = args[index] if index < len(args) else None
                self.check_format(state, target, cb, site)
                checked.append((target, cb, state.get(target)))
            check = rule.get("check_output_init")
            if check:
                skip = int(check["skip_if"][1:])
                active = params[skip] if skip < len(params) else 0
                if active is None:
                    self.report(
                        "unknown-format", site, "", "conditional pack init", "unknown"
                    )
                elif not active:
                    i = check["argument"]
                    output = args[i] if i < len(args) else None
                    self.check_format(state, "out", output, site)
                    checked.append(("out", output, state.get("out")))
            if slot == self.rules["stride"]["slot"]:
                state.pop("stride", None)
            self.set_stride(state, name, params, args, site)
            cfg = Config(
                op,
                tuple(values.items()),
                site,
                reset_for(rule, values),
                args + params,
                tuple(checked),
            )
            self.visit(loops, slot, cfg)
            if (
                rule["hoist"]
                and previous == cfg
                and not cfg.reset
                and None not in cfg.signature
            ):
                for loop in mandatory:
                    self.repeated.add(((loop, slot), cfg))
            state[slot] = cfg
            return

        if not previous:
            self.report("missing-init", site, "", f"{name} requires {rule['init']}")
            return
        if previous.operation in rule.get("also_accept", {}).get(name, {}).get(
            "after", ()
        ):
            return
        if previous.operation != op:
            self.report(
                "intervening-init",
                site,
                previous.site,
                f"{name} follows {previous.operation}, needs {rule['init']}",
            )
            return
        for field, before in previous.values:
            after = values[field]
            if before is None or after is None:
                self.report(
                    "unknown-argument",
                    site,
                    previous.site,
                    f"{field} is unknown",
                    "unknown",
                )
            elif before != after:
                self.report(
                    "argument-mismatch",
                    site,
                    previous.site,
                    f"{field}: {before} -> {after}",
                )
        inputs = rule.get("execute_inputs", {})
        conditions = rule.get("swap_inputs_when")
        if conditions:
            if any(values[k] is None for k in conditions):
                self.report(
                    "unknown-format",
                    site,
                    previous.site,
                    "cannot determine input order",
                    "unknown",
                )
                inputs = {}
            elif all(
                (values[k] == expected) == (op == "==")
                for k, (op, expected) in conditions.items()
            ):
                inputs = {"A": inputs["B"], "B": inputs["A"]}
        for target, index in inputs.items():
            target = route_input(rule, target, values)
            if target is None:
                self.report(
                    "unknown-format",
                    site,
                    previous.site,
                    "unresolved unpacker selection",
                    "unknown",
                )
                continue
            cb = args[index] if index < len(args) else None
            if cb is None or (target, cb, state.get(target)) not in previous.checked:
                self.check_format(state, target, cb, site)
        if "output" in rule and not form.get("skip_output"):
            index = rule["output"]
            cb = args[index] if index < len(args) else None
            if cb is None or ("out", cb, state.get("out")) not in previous.checked:
                self.check_format(state, "out", cb, site)
        if slot == self.rules["stride"]["slot"] and "stride" in state:
            at, changed = state["stride"]
            if changed is not None:
                self.report(
                    "tilize-stride",
                    site,
                    at,
                    f"packer was reconfigured at {changed} after tilize initialization",
                )
