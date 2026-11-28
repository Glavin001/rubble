#!/usr/bin/env python3
"""Read an LS-DYNA keyword deck (the subset a full-vehicle crash model uses) and cache it.

Stage-1 tool of the FE-import spike (engine/docs/fe-import-spike.md). Standard library
only. The deck is untrusted data: this script only reads it.

    python3 -I engine/tools/fe-import/lsdyna_deck.py DECK_DIR/combine.key OUT_DIR

follows *INCLUDE / *INCLUDE_TRANSFORM (the transformed include, a barrier, is parsed
and kept apart as "barrier" parts, with the include's id offsets applied), and writes
OUT_DIR/deck.pickle: nodes, elements, parts, sections, materials, curves, connections,
joints, contacts, loads and added masses, plus counts.

Formats handled: standard fixed-width cards (I8 element/node cards, I10 others), free
format (comma separated), long format (keyword suffix " +" or "*KEYWORD LONG": every
field 20 wide, untested on a real deck), *PARAMETER / *PARAMETER_EXPRESSION values
referenced as &NAME (expressions limited to products/quotients/sums of names and
numbers), *_TITLE variants (title line first) and *_ID variants of the connection cards.
A blank line inside a keyword is a card of defaults and is kept as one.
"""
import math
import os
import pickle
import re
import sys
from array import array

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lsdyna_cards import CardsMixin, num  # noqa: E402

W8 = {  # keywords whose cards use 8-wide integer fields
    "*NODE": [8, 16, 16, 16, 8, 8],
    "*ELEMENT_SHELL": [8] * 10,
    "*ELEMENT_SOLID": [8] * 10,
    "*ELEMENT_BEAM": [8] * 10,
    "*ELEMENT_DISCRETE": [8, 8, 8, 8, 8, 16, 8, 16],
    "*ELEMENT_MASS": [8, 8, 16, 8],
    "*ELEMENT_MASS_PART": [8, 16, 16, 8],
    "*ELEMENT_INERTIA": [8, 8, 8],
    "*ELEMENT_SEATBELT_ACCELEROMETER": [10] * 8,
}
W10 = {k: [10 if w == 8 else w for w in v] for k, v in W8.items()}   # the "%" (I10) format
PART_OPTION_CARDS = {"INERTIA": 3, "CONTACT": 1, "PRINT": 1, "ATTACHMENT": 0, "NODES": 1}
BEAM_OPTION_CARDS = {"THICKNESS": 1, "SCALAR": 1, "SCALR": 1, "SECTION": 1, "PID": 1, "OFFSET": 1,
                     "ORIENTATION": 1, "WARPAGE": 1, "ELBOW": 1}
MAT_NUMBERS = {"001": "ELASTIC", "002": "ORTHOTROPIC_ELASTIC", "003": "PLASTIC_KINEMATIC", "006": "VISCOELASTIC",
               "007": "BLATZ-KO_RUBBER", "009": "NULL", "020": "RIGID", "024": "PIECEWISE_LINEAR_PLASTICITY",
               "026": "HONEYCOMB", "057": "LOW_DENSITY_FOAM", "063": "CRUSHABLE_FOAM",
               "098": "SIMPLIFIED_JOHNSON_COOK", "100": "SPOTWELD",
               "123": "MODIFIED_PIECEWISE_LINEAR_PLASTICITY", "S01": "SPRING_ELASTIC", "S02": "DAMPER_VISCOUS"}
SPRING_MATS = ("SPRING_", "DAMPER_", "S0", "S1")

FUNCS = {n: getattr(math, n) for n in ("sin", "cos", "tan", "asin", "acos", "atan", "sqrt", "exp", "log", "log10")}
FUNCS["abs"] = abs


class Deck(CardsMixin):
    def __init__(self):
        self.params = {}
        self.node_id = {}            # nid -> index
        self.xyz = array("d")
        self.shell_pid = array("l"); self.shell_n = array("l"); self.shell_eid = array("l")   # 4 nids each
        self.solid_pid = array("l"); self.solid_n = array("l"); self.solid_eid = array("l")   # 8 nids each
        self.beam_pid = array("l"); self.beam_n = array("l"); self.beam_eid = array("l")      # 2 nids each
        self.discrete = []           # (eid, pid, n1, n2)
        self.elmass = []             # (eid, nid, mass, pid, source, file)
        self.elinertia = []          # (eid, nid, mass, (ixx, ixy, ixz, iyy, iyz, izz), file)
        self.mass_part = []          # (pid, addmass, finmass, source, file)
        self.mass_part_set = []      # (sid, addmass, finmass, source, file)
        self.parts = {}              # pid -> dict(title, secid, mid, source, file)
        self.sections = {}           # secid -> dict(kind, ...)
        self.mats = {}               # mid -> dict(type, ro, e, pr, sigy, etan, lcss, title)
        self.mat_adds = []           # (keyword, mid): *MAT_ADD_* cards, not materials
        self.curves = {}             # lcid -> list of (a, o)
        self.spotwelds = []          # (n1, n2)
        self.weld_spot_sets = []     # nsid of *CONSTRAINED_GENERALIZED_WELD_SPOT
        self.nrb = []                # (pid, nsid)
        self.extra_nodes = []        # (pid, nsid)
        self.extra_node_single = []  # (pid, nid)
        self.rigid_bodies = []       # (pidm, pids)
        self.joints = {}             # type -> count
        self.joint_list = []         # dict(kw, type, nodes, file)
        self.contacts = []           # (keyword, block)
        self.node_sets = {}          # sid -> list of nids
        self.part_sets = {}          # sid -> list of pids
        self.segment_sets = {}       # sid -> list of nids (corners of every segment)
        self.shell_sets = {}         # sid -> list of shell eids
        self.general_sets = []       # (keyword, sid, option cards): *SET_*_GENERAL, expanded by fe_parts
        self.set_adds = []           # (node|part, sid, child set ids): *SET_*_ADD
        self.load_body = []          # (axis, lcid, sf)
        self.init_vel = []           # (keyword, (vx, vy, vz), file)
        self.timestep = None         # dict(tssfac, dt2ms)
        self.keyword_counts = {}
        self.files = []
        self.include_stack = []
        self.root = None
        self.off = dict(n=0, e=0, p=0, m=0, s=0, f=0)
        self.W = W8
        self.cur_file = None

    # ---------------- field handling ----------------
    def val(self, s):
        s = s.strip()
        if not s:
            return None
        if s.startswith("&"):
            return self.params.get(s[1:].strip().upper())
        if s[0] == "-" and len(s) > 1 and s[1] == "&":
            v = self.params.get(s[2:].strip().upper())
            return None if v is None else -v
        try:
            return float(s)
        except ValueError:
            return s

    def fields(self, line, widths, long_fmt):
        if "," in line:
            return [self.val(x) for x in line.split(",")] + [None] * len(widths)
        if long_fmt:
            widths = [20] * len(widths)
        out, p = [], 0
        for w in widths:
            out.append(self.val(line[p:p + w]))
            p += w
        return out

    def param_name(self, line, k, widths, long_fmt):
        """The *PARAMETER a field names (&NAME), or None."""
        if "," in line:
            parts = line.split(",")
            s = parts[k] if k < len(parts) else ""
        else:
            w = [20] * len(widths) if long_fmt else widths
            s = line[sum(w[:k]):sum(w[:k + 1])]
        s = s.strip().lstrip("-")
        return s[1:].strip().upper() if s.startswith("&") else None

    def eval_expr(self, expr):
        expr = expr.split("$")[0].strip()

        def name(m):  # a parameter (with or without &) becomes its number; a function stays
            n = m.group(1)
            if n.lower() in FUNCS and m.group(0)[0] != "&":
                return n.lower()
            if n.upper() not in self.params:
                raise ValueError("unknown name %s in parameter expression: %s" % (n, expr))
            return repr(self.params[n.upper()])
        tok = re.sub(r"&?\b([A-Za-z_][A-Za-z0-9_]*)\b", name, expr.replace("**", "^").replace("^", "**"))
        rest = re.sub("|".join(r"\b%s\b" % n for n in FUNCS), "", tok)
        if not re.fullmatch(r"[0-9eE+\-*/(). ]+", rest):
            raise ValueError("unsupported parameter expression: " + expr)
        # numbers, arithmetic and the listed numeric functions only (checked above)
        return float(eval(tok, {"__builtins__": {}}, FUNCS))

    def I(self, x, kind):   # an id read from a card, with the transformed include's offset
        return int(x) + self.off[kind] if num(x) and x > 0 else (int(x) if num(x) else 0)

    # ---------------- reading ----------------
    def read(self, path, source="vehicle"):
        path = os.path.abspath(path)
        if self.root is None:
            self.root = os.path.dirname(path)
        self.files.append((path, source))
        prev_file, self.cur_file = self.cur_file, os.path.relpath(path, self.root)
        base = os.path.dirname(path)
        kw, long_fmt, block = None, False, []
        with open(path, "r", encoding="latin-1") as f:
            for raw in f:
                line = raw.rstrip("\r\n")
                if line and line[0] == "$":
                    continue
                if line and line[0] == "*":
                    self._flush(kw, block, source, base, long_fmt)
                    parts = line.split()
                    kw = parts[0].upper()
                    long_fmt = (len(parts) > 1 and parts[1] == "+") or kw.endswith("+")
                    i10 = (len(parts) > 1 and parts[1] == "%") or kw.endswith("%")
                    kw = kw.rstrip("+%")
                    if kw == "*KEYWORD" and "LONG" in line.upper():
                        self.long_all = True
                    if kw == "*KEYWORD" and re.search(r"I10\s*=\s*Y", line.upper()):
                        self.i10_all = True
                    self.W = W10 if i10 or getattr(self, "i10_all", False) else W8
                    long_fmt = long_fmt or getattr(self, "long_all", False)
                    self.keyword_counts[(source, kw)] = self.keyword_counts.get((source, kw), 0) + 1
                    block = []
                    self._stream_kw = kw if kw == "*NODE" or kw.startswith("*ELEMENT_") else None
                    self._pending = None
                    continue
                if kw is None:
                    continue
                if self._stream_kw:
                    if line.strip():
                        self._element_line(kw, line, source, long_fmt)
                else:
                    block.append(line)
        self._flush(kw, block, source, base, long_fmt)
        self.cur_file = prev_file
        if prev_file is None:
            self.resolve_set_adds()

    def _element_line(self, kw, line, source, lf):
        o = self.off
        if kw == "*NODE":
            f = self.fields(line, self.W["*NODE"], lf)
            nid = int(f[0]) + o["n"]
            if nid in self.node_id:
                raise ValueError("duplicate node %d" % nid)
            self.node_id[nid] = len(self.xyz) // 3
            p = [f[1] or 0.0, f[2] or 0.0, f[3] or 0.0]
            if source != "vehicle":
                t = getattr(self, "_transl", None)
                if t:
                    p = [p[k] + t[k] for k in range(3)]
                self.barrier_nodes = getattr(self, "barrier_nodes", set()); self.barrier_nodes.add(nid)
            self.xyz.extend(p)
        elif kw == "*ELEMENT_SHELL":
            f = self.fields(line, self.W[kw], lf)
            n = [int(x) + o["n"] for x in f[2:6] if x is not None]
            if len(n) == 3:
                n.append(n[2])
            if len(f) > 6 and any(x for x in f[6:10] if x):
                raise ValueError("8-node shells not supported")
            self.shell_eid.append(int(f[0]) + o["e"]); self.shell_pid.append(int(f[1]) + o["p"]); self.shell_n.extend(n)
        elif kw == "*ELEMENT_SOLID":
            f = self.fields(line, self.W[kw], lf)
            pend = self._pending
            if pend is not None:  # the node line of a two-line element
                self._pending = None
                f = [pend[0], pend[1]] + f
            elif len([x for x in f if x is not None]) <= 2:
                self._pending = (f[0], f[1])
                return
            n = [int(x) + o["n"] for x in f[2:12] if x is not None]
            if len(n) == 10:  # a 10-node tetrahedron: its 4 corner nodes
                n = n[:4]
            if len(n) == 4:
                n = [n[0], n[1], n[2], n[2], n[3], n[3], n[3], n[3]]
            elif len(n) == 6:
                n = [n[0], n[1], n[2], n[2], n[3], n[4], n[5], n[5]]
            self.solid_eid.append(int(f[0]) + o["e"]); self.solid_pid.append(int(f[1]) + o["p"]); self.solid_n.extend(n)
        elif kw.startswith("*ELEMENT_BEAM"):
            opts = [t for t in kw[len("*ELEMENT_BEAM"):].split("_") if t]
            extra = sum(BEAM_OPTION_CARDS.get(t, 0) for t in opts)
            if self._pending:   # an option card of the element read before
                self._pending -= 1
                return
            f = self.fields(line, self.W["*ELEMENT_BEAM"], lf)
            self.beam_eid.append(int(f[0]) + o["e"]); self.beam_pid.append(int(f[1]) + o["p"])
            self.beam_n.extend([int(f[2]) + o["n"], int(f[3]) + o["n"]])
            self._pending = extra or None
            unknown = [t for t in opts if t not in BEAM_OPTION_CARDS]
            if unknown:
                self._count_other(kw + " (option not understood, read as one line)")
        elif kw == "*ELEMENT_DISCRETE":
            f = self.fields(line, self.W[kw], lf)
            self.discrete.append((int(f[0]) + o["e"], int(f[1]) + o["p"], int(f[2]) + o["n"], int(f[3]) + o["n"]))
        elif kw == "*ELEMENT_MASS":
            f = self.fields(line, self.W[kw], lf)
            self.elmass.append((int(f[0]) + o["e"], int(f[1]) + o["n"], float(f[2] or 0.0), f[3], source, self.cur_file,
                                self.param_name(line, 2, self.W[kw], lf)))
        elif kw == "*ELEMENT_MASS_NODE_SET":   # EID NSID MASS PID: the mass shared equally by the set's nodes
            f = self.fields(line, self.W["*ELEMENT_MASS"], lf)
            self.elmass_set = getattr(self, "elmass_set", [])
            self.elmass_set.append((int(f[0]) + o["e"], int(f[1]) + o["s"], float(f[2] or 0.0), f[3], source,
                                    self.cur_file, self.param_name(line, 2, self.W["*ELEMENT_MASS"], lf)))
        elif kw in ("*ELEMENT_MASS_PART", "*ELEMENT_MASS_PART_SET"):
            f = self.fields(line, self.W["*ELEMENT_MASS_PART"], lf)
            rec = (int(f[0]) + o["p" if kw == "*ELEMENT_MASS_PART" else "s"], float(f[1] or 0.0), float(f[2] or 0.0),
                   source, self.cur_file, self.param_name(line, 1, self.W["*ELEMENT_MASS_PART"], lf))
            (self.mass_part if kw == "*ELEMENT_MASS_PART" else self.mass_part_set).append(rec)
        elif kw == "*ELEMENT_INERTIA":
            if self._pending is None:
                f = self.fields(line, self.W[kw], lf)
                self._pending = (int(f[0]) + o["e"], int(f[1]) + o["n"])
            else:
                f = self.fields(line, [10] * 7, lf)
                eid, nid = self._pending
                self._pending = None
                self.elinertia.append((eid, nid, float(f[6] or 0.0), tuple(float(x or 0.0) for x in f[:6]), self.cur_file))
        else:
            self._count_other(kw)

    def _count_other(self, kw):
        self.other_elements = getattr(self, "other_elements", {})
        self.other_elements[kw] = self.other_elements.get(kw, 0) + 1

    def _flush(self, kw, block, source, base, lf):
        if kw is None or not block:
            return
        F = lambda line, n=8, w=10: self.fields(line, [w] * n, lf)
        cards = [ln for ln in block if ln.strip()]   # for keywords whose blank lines carry nothing
        o = self.off
        if kw == "*PARAMETER":
            for line in cards:
                # up to four (type, name, value) triples a line, 20 columns each
                for p in range(0, len(line.rstrip()), 20):
                    typ, name, v = line[p:p + 1], line[p + 1:p + 10].strip().upper(), line[p + 10:p + 20]
                    if typ.strip() in ("R", "I"):
                        self.params[name] = float(v)
                    elif p == 0:  # older layout: name and value in 10-wide fields
                        self.params[line[0:10].strip().upper()] = float(line[10:20])
        elif kw == "*PARAMETER_EXPRESSION":
            for line in cards:
                self.params[line[1:10].strip().upper()] = self.eval_expr(line[10:])
        elif kw == "*INCLUDE":
            for line in cards:
                self.include_stack.append(line.strip())
                self.read(os.path.join(base, line.strip()), source)
        elif kw == "*INCLUDE_TRANSFORM":
            # card 1 the file; card 2 IDNOFF IDEOFF IDPOFF IDMOFF IDSOFF IDFOFF IDDOFF; card 3 IDROFF;
            # card 4 FCTMAS FCTTIM FCTLEN FCTTEM INCOUT; card 5 TRANID. The parts are kept apart
            # ("barrier"); a TRANSL transformation is applied to its nodes, other ones are not.
            fname = block[0].strip()
            c2 = F(block[1]) if len(block) > 1 else [None] * 8
            offs = dict(n=c2[0], e=c2[1], p=c2[2], m=c2[3], s=c2[4], f=c2[5])
            tranid = F(block[4], 1)[0] if len(block) >= 5 else None
            self.include_transform = (fname, tranid)
            saved = dict(self.off)
            self.off = {k: int(v) if num(v) else 0 for k, v in offs.items()}
            self._transl = None
            for line in getattr(self, "transformations", {}).get(int(tranid) if num(tranid) else -1, []):
                f = self.fields(line, [10] * 8, lf)
                if isinstance(f[0], str) and f[0].upper() == "TRANSL":
                    self._transl = [f[1] or 0.0, f[2] or 0.0, f[3] or 0.0]
                else:
                    self.transform_not_applied = getattr(self, "transform_not_applied", []) + [line.strip()]
            self.read(os.path.join(base, fname), "barrier")
            self.off, self._transl = saved, None
        elif kw == "*DEFINE_TRANSFORMATION":
            self.transformations = getattr(self, "transformations", {})
            self.transformations[int(F(cards[0], 1)[0])] = cards[1:]
        elif kw == "*PART" or kw.startswith("*PART_") and set(kw[6:].split("_")) <= set(PART_OPTION_CARDS):
            # title, card 1, then each option's cards: INERTIA (XC YC ZC TM IRCS NODEID; IXX IXY IXZ IYY
            # IYZ IZZ; VTX..VRZ; with IRCS = 1 one more), CONTACT, PRINT, ATTACHMENT_NODES (one each)
            opts = kw[6:].split("_") if kw != "*PART" else []
            i = 0
            while i + 1 < len(block):
                title, f = block[i].strip(), F(block[i + 1])
                if not num(f[0]):
                    i += 1
                    continue
                pid = int(f[0]) + o["p"]
                d = dict(title=title, secid=self.I(f[1], "p") if f[1] else None,
                         mid=self.I(f[2], "m") if f[2] else None, source=source, hgid=f[4], file=self.cur_file)
                i += 2
                if "INERTIA" in opts and i + 2 < len(block):
                    c3, c4 = F(block[i]), F(block[i + 1])
                    d["inertia"] = dict(c=[c3[k] or 0.0 for k in range(3)], tm=c3[3] or 0.0,
                                        nodeid=self.I(c3[5], "n") if num(c3[5]) and c3[5] > 0 else None,
                                        I6=[x or 0.0 for x in c4[:6]], ircs=c3[4] or 0)
                    i += 3 + (1 if c3[4] == 1 else 0)
                i += sum(PART_OPTION_CARDS[t] for t in opts if t != "INERTIA")
                self.parts[pid] = d
        elif kw.startswith("*PART_"):
            self.part_options_unread = getattr(self, "part_options_unread", []) + [kw]
        elif kw.startswith("*SECTION_"):
            b = block[1:] if kw.endswith("_TITLE") else block
            kind = kw[len("*SECTION_"):].replace("_TITLE", "")
            step = {"SHELL": 2, "BEAM": 2, "DISCRETE": 2, "SOLID": 1}.get(kind, len(b))
            i = 0
            while i < len(b):
                c1 = F(b[i])
                if not num(c1[0]):
                    i += 1
                    continue
                sid = int(c1[0]) + o["p"]
                d = dict(kind=kind, elform=c1[1], title=block[0].strip() if kw.endswith("_TITLE") else None)
                c2 = F(b[i + 1]) if step == 2 and i + 1 < len(b) else [None] * 8
                if kind == "SHELL":
                    t = [x for x in c2[0:4] if num(x)]
                    d.update(t=sum(t) / len(t) if t else 0.0, t4=c2[0:4], nip=c1[3], marea=c2[5] or 0.0)
                    if num(c1[6]) and c1[6] == 1:   # ICOMP: integration-point angles follow
                        i += int(math.ceil((c1[3] or 2) / 8))
                elif kind == "BEAM":
                    d.update(cst=c1[4], nsm=c1[6] or 0.0, card2=c2)
                self.sections[sid] = d
                i += step
        elif kw.startswith("*MAT_"):
            is_title = kw.endswith("_TITLE")
            b = block[1:] if is_title else block
            while b and not b[0].strip():
                b = b[1:]
            typ = kw[len("*MAT_"):].replace("_TITLE", "")
            typ = MAT_NUMBERS.get(typ, typ)
            if typ.startswith(("ADD_", "THERMAL_")) or not b:
                self.mat_adds.append((kw, b[0][:10].strip() if b else None))
                return
            c1 = F(b[0])
            mid = self.I(c1[0], "m")
            d = dict(type=typ, title=block[0].strip() if is_title else None, ro=None)
            if typ.startswith(SPRING_MATS):
                d.update(k=c1[1])
            else:
                d.update(ro=c1[1], e=c1[2], pr=c1[3])
            c2 = F(b[1]) if len(b) > 1 else [None] * 8
            if typ in ("PIECEWISE_LINEAR_PLASTICITY", "MODIFIED_PIECEWISE_LINEAR_PLASTICITY"):
                d.update(sigy=c1[4], etan=c1[5], fail=c1[6], c=c2[0], p=c2[1],
                         lcss=self.I(c2[2], "f") if num(c2[2]) and c2[2] > 0 else None)
            elif typ == "PLASTIC_KINEMATIC":
                d.update(sigy=c1[4], etan=c1[5], c=c2[0], p=c2[1])
            elif typ.startswith("SIMPLIFIED_JOHNSON_COOK"):
                d.update(sigy=c2[0], jc_b=c2[1], jc_n=c2[2], jc_c=c2[3])
            elif typ.startswith("SPOTWELD"):
                d.update(sigy=c1[4], etan=c1[5])
            elif typ == "LOW_DENSITY_FOAM":
                d.update(e=c1[2], lcid=c1[3])
            elif typ == "BLATZ-KO_RUBBER":
                d.update(g=c1[2], e=None, pr=None)
            elif typ == "NULL":
                d.update(e=c1[6], pr=c1[7])
            self.mats[mid] = d
        elif kw.startswith("*DEFINE_CURVE"):
            b = cards[1:] if kw.endswith("_TITLE") else cards
            c1 = F(b[0])
            lcid = self.I(c1[0], "f")
            sfa = c1[2] or 1.0; sfo = c1[3] or 1.0
            sfa = sfa if sfa != 0 else 1.0; sfo = sfo if sfo != 0 else 1.0
            pts = []
            for line in b[1:]:
                f = self.fields(line, [20, 20], lf)
                if num(f[0]) and num(f[1]):
                    pts.append((f[0] * sfa, f[1] * sfo))
            self.curves[lcid] = pts
        elif kw in ("*CONSTRAINED_SPOTWELD_ID", "*CONSTRAINED_SPOTWELD"):
            step = 2 if kw.endswith("_ID") else 1
            for i in range(0, len(cards) - step + 1, step):
                f = F(cards[i + step - 1])
                self.spotwelds.append((int(f[0]) + o["n"], int(f[1]) + o["n"]))
        elif kw.startswith("*CONSTRAINED_GENERALIZED_WELD_SPOT"):
            step = 3 if kw.endswith("_ID") else 2
            for i in range(0, len(block) - step + 1, step):
                f = F(block[i + step - 2])
                if num(f[0]):
                    self.weld_spot_sets.append(int(f[0]) + o["s"])
        elif kw.startswith("*CONSTRAINED_NODAL_RIGID_BODY"):
            opt = kw[len("*CONSTRAINED_NODAL_RIGID_BODY"):]
            per = 1 + ("SPC" in opt) + 2 * ("INERTIA" in opt)
            if "INERTIA" in opt:   # its mass and inertia replace the nodes' (not applied here)
                self.nrb_inertia = getattr(self, "nrb_inertia", 0) + 1
            for i in range(0, len(cards), per):
                f = F(cards[i])
                if num(f[0]) and len(f) > 2 and num(f[2]):
                    self.nrb.append((int(f[0]) + o["p"], int(f[2]) + o["s"]))
        elif kw == "*CONSTRAINED_EXTRA_NODES_SET":
            for line in cards:
                f = F(line)
                self.extra_nodes.append((int(f[0]) + o["p"], int(f[1]) + o["s"]))
        elif kw == "*CONSTRAINED_EXTRA_NODES_NODE":
            for line in cards:
                f = F(line)
                self.extra_node_single.append((int(f[0]) + o["p"], int(f[1]) + o["n"]))
        elif kw == "*CONSTRAINED_RIGID_BODIES":
            for line in cards:
                f = F(line)
                self.rigid_bodies.append((int(f[0]) + o["p"], int(f[1]) + o["p"]))
        elif kw.startswith("*CONSTRAINED_JOINT_") and not kw.startswith("*CONSTRAINED_JOINT_STIFFNESS"):
            self.joints[kw] = self.joints.get(kw, 0) + 1
            toks = kw[len("*CONSTRAINED_JOINT_"):].split("_")
            typ = "_".join(t for t in toks if t not in ("ID", "FAILURE", "LOCAL")).lower()
            step = 1 + ("ID" in toks) + ("FAILURE" in toks) + ("LOCAL" in toks)
            for i in range(0, len(block) - step + 1, step):
                f = F(block[i + ("ID" in toks)])
                self.joint_list.append(dict(kw=kw, type=typ, file=self.cur_file,
                                            nodes=[int(x) + o["n"] if num(x) and x > 0 else 0 for x in f[:6]]))
        elif kw.startswith("*CONTACT_"):
            self.contacts.append((kw, block))
        elif kw.startswith("*SET_") and kw.removesuffix("_TITLE").endswith("_GENERAL"):
            b = cards[1:] if kw.endswith("_TITLE") else cards     # (keyword, id, option cards)
            self.general_sets.append((kw, self.I(F(b[0])[0], "s"), b[1:], dict(self.off)))
        elif kw.startswith(("*SET_NODE", "*SET_PART", "*SET_SEGMENT", "*SET_SHELL")):
            self._set(kw, cards, F)
        elif kw.startswith("*LOAD_BODY_") and kw[-1] in "XYZ" and len(kw) == len("*LOAD_BODY_X"):
            f = F(cards[0])
            self.load_body.append((kw[-1].lower(), f[0], f[1]))
        elif kw.startswith("*INITIAL_VELOCITY"):
            self._init_vel(kw, block, F)
        elif kw == "*CONTROL_TIMESTEP":
            f = F(block[0])
            self.timestep = dict(tssfac=f[1], dt2ms=f[4])

def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    deck = Deck()
    deck.read(sys.argv[1])
    os.makedirs(sys.argv[2], exist_ok=True)
    out = os.path.join(sys.argv[2], "deck.pickle")
    with open(out, "wb") as f:
        pickle.dump(deck.__dict__, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("nodes", len(deck.node_id), "shells", len(deck.shell_pid), "solids", len(deck.solid_pid),
          "beams", len(deck.beam_pid), "discrete", len(deck.discrete), "mass elems", len(deck.elmass),
          "parts", len(deck.parts), "sections", len(deck.sections), "mats", len(deck.mats),
          "curves", len(deck.curves), "spotwelds", len(deck.spotwelds), "nrb", len(deck.nrb))
    print("params", deck.params)
    print("other elements", getattr(deck, "other_elements", {}))
    print("wrote", out)


if __name__ == "__main__":
    main()
