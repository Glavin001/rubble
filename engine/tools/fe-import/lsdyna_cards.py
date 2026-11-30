"""Secondary card readers of lsdyna_deck.Deck (sets, set unions, initial velocities), kept apart
to keep the reader short. Standard library only; the deck is only read."""


def num(x):
    return isinstance(x, float)


class CardsMixin:
    def _id_lists(self, lines, F, kind):
        ids = []
        for line in lines:
            ids.extend(int(x) + self.off[kind] for x in F(line) if num(x) and x > 0)
        return ids

    def resolve_set_adds(self):
        """*SET_*_ADD: the union of its child sets (children defined anywhere, ADDs of ADDs too)."""
        for _ in range(8):
            changed = False
            for kind, sid, kids in self.set_adds:
                tgt = self.node_sets if kind == "node" else self.part_sets
                ids = sorted({i for k in kids for i in tgt.get(k, [])})
                if tgt.get(sid) != ids:
                    tgt[sid] = ids; changed = True
            if not changed:
                break

    def _set(self, kw, cards, F):
        title = kw.endswith("_TITLE")
        b = cards[1:] if title else cards
        name = kw[:-len("_TITLE")] if title else kw
        collect = name.endswith("_COLLECT")      # several cards with one id make one set
        name = name.removesuffix("_COLLECT")
        sid = self.I(F(b[0])[0], "s")
        if name in ("*SET_NODE_LIST", "*SET_NODE"):
            self.node_sets[sid] = (self.node_sets.get(sid, []) if collect else []) + self._id_lists(b[1:], F, "n")
        elif name in ("*SET_PART_LIST", "*SET_PART"):
            self.part_sets[sid] = (self.part_sets.get(sid, []) if collect else []) + self._id_lists(b[1:], F, "p")
        elif name in ("*SET_NODE_ADD", "*SET_PART_ADD"):   # resolved once everything is read
            self.set_adds.append(("node" if "NODE" in name else "part", sid, self._id_lists(b[1:], F, "s")))
        elif name in ("*SET_NODE_LIST_GENERATE", "*SET_PART_LIST_GENERATE"):
            k = "n" if "NODE" in name else "p"
            ids = []
            for line in b[1:]:
                f = [int(x) for x in F(line) if num(x)]
                for j in range(0, len(f) - 1, 2):
                    ids.extend(v + self.off[k] for v in range(f[j], f[j + 1] + 1))
            (self.node_sets if k == "n" else self.part_sets)[sid] = ids
        elif name == "*SET_SEGMENT":
            self.segment_sets[sid] = self._id_lists(b[1:], lambda ln: F(ln)[:4], "n")
        elif name in ("*SET_SHELL_LIST", "*SET_SHELL"):
            self.shell_sets[sid] = self._id_lists(b[1:], F, "e")
        else:
            self.general_sets.append((kw, sid, cards, dict(self.off)))

    def _init_vel(self, kw, block, F):
        cards = [ln for ln in block if ln.strip()]
        if kw == "*INITIAL_VELOCITY_GENERATION":
            for i in range(0, len(block) - 1, 2):   # ID STYP (1 part set, 2 part, 3 node set) OMEGA VX VY VZ
                f = F(block[i])
                sid, styp = self.I(f[0], "s" if f[1] in (1.0, 3.0) else "p"), int(f[1] or 0)
                tgt = ("all",) if sid == 0 else ({1: "part_set", 2: "part", 3: "node_set"}.get(styp, "?"), sid)
                self.init_vel.append((kw, (f[3] or 0.0, f[4] or 0.0, f[5] or 0.0), self.cur_file, tgt))
        elif kw == "*INITIAL_VELOCITY":   # NSID NSIDEX BOXID; VX VY VZ
            f0 = F(block[0])
            f = F(block[1]) if len(block) > 1 else [None] * 3
            tgt = ("node_set", self.I(f0[0], "s")) if num(f0[0]) and f0[0] > 0 else ("all",)
            if num(f0[1]) and f0[1] > 0 or num(f0[2]) and f0[2] > 0:
                tgt = tgt + ("with an exempted set or a box",)
            self.init_vel.append((kw, (f[0] or 0.0, f[1] or 0.0, f[2] or 0.0), self.cur_file, tgt))
        elif kw == "*INITIAL_VELOCITY_RIGID_BODY":
            for line in cards:
                f = F(line)
                self.init_vel.append((kw, (f[1] or 0.0, f[2] or 0.0, f[3] or 0.0), self.cur_file, ("part", self.I(f[0], "p"))))
        else:
            self.init_vel_skipped = getattr(self, "init_vel_skipped", []) + [kw]
