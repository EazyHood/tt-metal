# SPDX-FileCopyrightText: © 2026 EazyHood
#
# SPDX-License-Identifier: Apache-2.0

"""Read GCC's pre-inlining tree-cfg dump. No compiler, source or log is executed."""

from __future__ import annotations

import posixpath
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

STRING_LITERAL = re.compile(r'"(?:[^"\\]|\\.)*"')


def syntax(text):
    """Keep offsets stable while hiding delimiters inside GCC string literals."""
    if '"' not in text:
        return text
    return STRING_LITERAL.sub(lambda match: "_" * len(match[0]), text)


def split_args(text):
    """Commas inside template arguments and function types do not split parameters."""
    if not text:
        return ()
    depth = start = 0
    items = []
    for index, ch in enumerate(syntax(text)):
        if ch in "<([{":
            depth += 1
        elif ch in ">)]}":
            depth = max(0, depth - 1)
        elif ch == "," and not depth:
            items.append(text[start:index].strip())
            start = index + 1
    items.append(text[start:].strip())
    return tuple(items)


DECL = re.compile(r"^;; Function (.*) \([^\n]+?, decl_uid=(\d+),", re.M)
TAG = re.compile(r"(?<=[\w)>}])D\.(\d+)\b")
IDENTITY = re.compile(r"@\d+$")


def resolve_declarations(dump):
    """Associate SFPI's -uid references with their own translation unit.

    In particular, GCC may print the same demangled name and arity for
    specializations on different lambdas. Keep those separate. Resolve a
    callback only when the bare name and its declaration ID both match.
    Leave the compiler's own D.123 temporaries intact.
    """
    if not re.search(r"\bkernel_mainD\.\d+ \(", dump):
        return dump
    names = {uid: name for name, uid in DECL.findall(dump)}
    counts = Counter(names.values())

    def suffix(uid):
        return "@" + uid if uid in names and counts[names[uid]] > 1 else ""

    def tag(match):
        uid = match[1]
        name = names.get(uid, "")
        if name.startswith("ckernel::sfpu::"):
            bare = short_name(name)
            pos = match.start() - len(bare)
            if pos > 0 and dump.startswith(bare, pos) and dump[pos - 1] in " (&":
                return name[len("ckernel::sfpu::") + len(bare) :] + suffix(uid)
        return suffix(uid)

    def title(match):
        name, uid = match.groups()
        return match[0].replace(
            ";; Function " + name, ";; Function " + name + suffix(uid), 1
        )

    # GCC sometimes quotes a marker in inline assembly or in string data.
    # Apply the substitution to code, keeping the original spelling of literals.
    def code(m):
        return m[0] if m[0].startswith('"') else tag(m)

    normalized = re.sub(STRING_LITERAL.pattern + "|" + TAG.pattern, code, dump)
    normalized = re.sub(
        r"(operator[^\w\s]+)D\.(\d+)(?= \()", lambda m: m[1] + suffix(m[2]), normalized
    )
    return DECL.sub(title, normalized)


def short_name(name):
    return IDENTITY.sub("", name).split("<", 1)[0].rsplit("::", 1)[-1]


def templates(name):
    name = IDENTITY.sub("", name)
    if not name.endswith(">"):
        return ()
    return split_args(name.partition("<")[2][:-1])


def location(path, line):
    path = posixpath.normpath(path.replace("\\", "/"))
    match = re.search(r"(?:^|/)((?:models|tests|tt-train|ttnn|tt_metal)/.*)$", path)
    return f"{match[1] if match else path.rsplit('/', 1)[-1]}:{line}"


LOC = re.compile(r"\[([^\]\n]+?):(\d+):\d+(?: discrim \d+)?\]\s*")
BLOCK = re.compile(r"^  <bb (\d+)> :\s*$", re.M)
SUCCESSORS = re.compile(r"^;; (\d+) succs \{([^}]*)\}", re.M)
LOOP = re.compile(
    r"^;; Loop [1-9]\d*\n;;  header (\d+), latch (\d+)\n;;  depth [^\n]+\n;;  nodes: ([\d ]+)",
    re.M,
)
DESCRIPTOR = re.compile(r"\b(\w+)\s*\[\s*\d+\s*\]\s*=\s*\{([\d,\s]+)\}")


@dataclass(frozen=True)
class Statement:
    at: str
    lhs: str
    expr: str
    callee: str = ""
    args: tuple = ()

    @property
    def key(self):
        return self.callee, len(self.args)


@dataclass
class Block:
    number: int
    targets: tuple
    statements: list = field(default_factory=list)
    condition: str = ""
    loops: tuple = ()
    end: str = ""
    mandatory: tuple = ()
    dominates_exit: bool = False


@dataclass
class Function:
    name: str
    params: tuple
    blocks: dict
    u32: frozenset = frozenset()
    boolean: frozenset = frozenset()

    @property
    def key(self):
        return self.name, len(self.params)


def parse_statement(expr, at):
    masked = syntax(expr)
    assignment = masked.find(" = ")
    start = assignment + 3 if assignment >= 0 else 0
    lhs = expr[:assignment] if assignment >= 0 else ""
    rhs = expr[start:]
    opening = masked.rfind(" (", start)
    name = expr[start:opening]
    if (
        opening >= 0
        and rhs.endswith(")")
        and not name.startswith(("if ", "switch ", "return "))
        and not name.startswith("(")
    ):
        return Statement(at, lhs, rhs, name, split_args(expr[opening + 2 : -1]))
    if lhs or rhs.startswith("return"):
        return Statement(at, lhs, rhs)
    return None


def parse_block(number, text, successors, loops):
    block = Block(
        number,
        successors,
        loops=tuple(head for head, nodes in loops if number in nodes),
    )
    branches = []
    for raw in text.splitlines():
        match = LOC.search(raw)
        at = location(match[1], match[2]) if match else ""
        stmt = LOC.sub("", raw).strip()
        # Aggregate-returning helpers carry this annotation after the semicolon.
        stmt = stmt.removesuffix(" [return slot optimization]").removesuffix(
            " [tail call]"
        )
        if at:
            block.end = at
        if stmt.startswith("if ("):
            block.condition = stmt[4:-1]
        elif stmt.startswith("goto <bb "):
            branches.append(int(stmt.split(">")[0].split()[-1]))
        elif stmt.endswith(";"):
            node = parse_statement(stmt[:-1], at)
            if node:
                block.statements.append(node)
    if block.condition:
        if len(branches) != 2 or set(branches) != set(successors):
            raise ValueError(f"unsupported conditional block {number}")
        block.targets = tuple(branches)
    return block


def mark_mandatory(blocks, loops):
    """A conditional init must not be suggested for unconditional hoisting."""
    predecessors = defaultdict(set)
    for number, block in blocks.items():
        for dest in block.targets:
            predecessors[dest].add(number)
    dom = {n: ({2} if n == 2 else set(blocks)) for n in blocks}
    changed = True
    while changed:
        changed = False
        for n in blocks:
            if n == 2 or not predecessors[n]:
                continue
            new = {n} | set.intersection(*(dom[p] for p in predecessors[n]))
            if new != dom[n]:
                dom[n] = new
                changed = True
    for block in blocks.values():
        block.mandatory = tuple(
            head
            for head, latch in loops
            if head in block.loops and latch in dom and block.number in dom[latch]
        )
        block.dominates_exit = bool(predecessors[1]) and all(
            block.number in dom[p] for p in predecessors[1]
        )


def functions(dump):
    """Index by specialization AND arity. Keep ambiguous overloads visible."""
    if not dump.rstrip().endswith("}"):
        raise ValueError("truncated SFPI CFG")
    if not LOC.search(dump):
        raise ValueError(
            "missing source locations, compile with -fdump-tree-cfg-lineno"
        )
    dump = resolve_declarations(dump)
    table = defaultdict(list)
    for part in dump.split(";; Function ")[1:]:
        start, sep, body = part.partition("\n{\n")
        if not sep:
            continue
        sig = start.rsplit("\n", 1)[-1]
        # GCC prints demangled specializations in the dump title.
        name = start.split("\n", 1)[0].rsplit(" (", 1)[0]
        if f"{name} (" not in sig or not sig.endswith(")"):
            continue
        args = split_args(sig.partition(name + " (")[2][:-1])
        params = tuple(arg.rsplit(" ", 1)[-1].lstrip("*&") for arg in args)
        successors = {
            int(bb): tuple(map(int, nums.split()))
            for bb, nums in SUCCESSORS.findall(start)
        }
        loops = [
            (int(head), frozenset(map(int, nums.split())))
            for head, _, nums in LOOP.findall(start)
        ]
        parts = BLOCK.split(body)
        blocks = {}
        for number, text in zip(parts[1::2], parts[2::2]):
            i = int(number)
            if i not in successors:
                raise ValueError(f"{name}: missing successors for block {i}")
            blocks[i] = parse_block(i, text, successors[i], loops)
        if blocks:
            if 2 not in blocks or any(
                t != 1 and t not in blocks for b in blocks.values() for t in b.targets
            ):
                raise ValueError(f"{name}: incomplete control-flow graph")
            mark_mandatory(
                blocks, [(int(h), int(latch)) for h, latch, _ in LOOP.findall(start)]
            )
            # Limit typed folding to named scalars declared by this body.
            # GCC temporaries with no declaration retain their unknown width.
            declarations = parts[0]

            def declared(pattern):
                return frozenset(
                    re.findall(
                        r"(?m)^[ \t]*(?:const )?(?:" + pattern + r") +(\w+);$",
                        declarations,
                    )
                )

            fn = Function(
                name,
                params,
                blocks,
                declared(r"uint32_t|unsigned int|long unsigned int"),
                declared("bool"),
            )
            table[fn.key].append(fn)
    # C1 (complete object) calls may alias C2 (base object) constructors.
    # Include every matching emitted body in the effect analysis. Overloads
    # that cannot reach a stateful call need no dispatch. Otherwise, require
    # one exact candidate, as for other ambiguous calls.
    constructors = defaultdict(list)
    for (full_name, count), group in table.items():
        bare = IDENTITY.sub("", full_name)
        prefix, sep, leaf = bare.rpartition("::")
        if (
            bare != full_name
            and sep
            and re.search(r"(?:^|::)" + re.escape(leaf) + r"(?:<.*>)?$", prefix)
        ):
            constructors[bare, count].extend(group)
    for key, group in constructors.items():
        if key not in table:
            table[key] = group

    if ("kernel_main", 0) not in table:
        raise ValueError(
            "missing compiled kernel_main (including the generated TT_KERNEL shim)"
        )
    return table


def descriptors(path: Path):
    if not path.is_file():
        return {}
    return {
        key: tuple(map(int, re.findall(r"\d+", values)))
        for key, values in DESCRIPTOR.findall(path.read_text(encoding="utf-8"))
    }


def lookup(arrays, key, index):
    items = arrays.get(key, ())
    if isinstance(index, int) and 0 <= index < len(items) and items[index] != 255:
        return items[index]
    return None


BINDING = re.compile(
    r"(DataflowBuffer::DataflowBuffer<[^()\n]+>) "
    r"\((&[\w.]+), TARGET_EXPR <(D\.\d+), \{\.id_=(\d+),"
)


TOKEN = re.compile(r"TARGET_EXPR <(D\.\d+), \{\.id_=(\d+), \.llk_metadata_=")


# Match complete, flat aggregates of nonnegative integral constants. Require
# the source location and the exact compiler temporary. A .LC number is not
# stable across translation units or sufficient to reconstruct its contents.
TEMP_LITERAL = re.compile(r"TARGET_EXPR <(D\.\d+), \{(\.\w+=\d+(?:, \.\w+=\d+)*)\}>")
CONST_LITERAL = re.compile(
    r"\bconst struct [\w:]+ (\w+) = \{(\.\w+=\d+(?:, \.\w+=\d+)*)\};"
)


def original_bindings(text):
    """Keep only lines which binding_ids can consume. Shared with replay cache."""
    return "\n".join(
        line
        for line in text.splitlines()
        if "{." in line
        and (".id_=" in line or TEMP_LITERAL.search(line) or CONST_LITERAL.search(line))
    )


def binding_ids(original):
    """Pair literal token IDs to the very same constructor in a TRISC's CFG."""
    ids = {}
    for line in original.splitlines():
        loc = LOC.match(line.lstrip())
        if not loc:
            continue
        where = location(loc[1], loc[2])
        for pattern in (TEMP_LITERAL, CONST_LITERAL):
            for literal in pattern.finditer(line):
                key = where, literal[1]
                fields = tuple(
                    (name, int(value))
                    for name, value in re.findall(r"\.(\w+)=(\d+)", literal[2])
                )
                ids[key] = (
                    fields
                    if key not in ids and len(dict(fields)) == len(fields)
                    else None
                )
        for token in TOKEN.finditer(line):
            key = location(loc[1], loc[2]), token[1]
            ids[key] = None if key in ids else int(token[2])
        match = BINDING.match(line.lstrip(), loc.end())
        if match:
            key = location(loc[1], loc[2]), match[1], match[2], match[3]
            # Duplicated keys are ambiguous, even when both literals agree.
            ids[key] = None if key in ids else int(match[4])
    return ids
