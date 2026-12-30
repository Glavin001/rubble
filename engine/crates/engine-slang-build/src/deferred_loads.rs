//! What Slang's CUDA emitter can miscompile and Metal and WGSL do not: a load kept as a pointer
//! and read past a store ([`deferred_load_hazards`]). The build refuses a source with one.

/// The buffer (`globalParams_0->NAME`) `text` names first.
fn buffer_in(text: &str) -> Option<String> {
    let at = text.find("globalParams_0->")? + "globalParams_0->".len();
    Some(word(&text[at..]).to_string())
}

/// The identifier `text` starts with.
fn word(text: &str) -> &str {
    let end = text
        .find(|c: char| !(c.is_alphanumeric() || c == '_'))
        .unwrap_or(text.len());
    &text[..end]
}

/// The first `_Sk` in `text`.
fn temp_in(text: &str) -> Option<String> {
    let name = word(&text[text.find("_S")?..]);
    (name.len() > 2).then(|| name.to_string())
}

/// Whether `text` reads through pointer `p`.
fn reads_through(text: &str, p: &str) -> bool {
    text.match_indices(p).any(|(at, _)| {
        word(&text[at..]) == p && (text[..at].ends_with('*') || text[at + p.len()..].starts_with("->"))
    })
}

/// A line's assignment: its target and its value.
fn assignment(t: &str) -> Option<(&str, &str)> {
    let (lhs, rhs) = t.split_once(" = ")?;
    // (Not a declaration: `T x = ...` stores to no buffer.)
    (!lhs.contains(' ') || lhs.starts_with('*') || lhs.starts_with('(')).then_some((lhs, rhs))
}

/// The functions a line calls (every `name(`).
fn calls(t: &str) -> impl Iterator<Item = &str> {
    t.match_indices('(').filter_map(|(at, _)| {
        let head = &t[..at];
        let from = head
            .rfind(|c: char| !(c.is_alphanumeric() || c == '_'))
            .map_or(0, |k| k + 1);
        (from < at).then(|| &head[from..])
    })
}

/// Per function of `cuda`, the buffers it stores to, itself or through what it calls.
fn stores_of_functions(cuda: &str) -> std::collections::HashMap<String, std::collections::BTreeSet<String>> {
    use std::collections::{BTreeSet, HashMap};
    let mut stores: HashMap<String, BTreeSet<String>> = HashMap::new();
    let mut callees: HashMap<String, BTreeSet<String>> = HashMap::new();
    let mut at: Option<String> = None;
    for line in cuda.lines() {
        if line.starts_with('}') {
            at = None;
        } else if line.starts_with("static __device__") || line.starts_with("extern") {
            at = line
                .split_once('(')
                .and_then(|(head, _)| head.split_whitespace().last())
                .map(|n| n.trim_start_matches('*').to_string());
        } else if let Some(f) = &at {
            let t = line.trim();
            let target = assignment(t).and_then(|(lhs, _)| buffer_in(lhs));
            let atomic = t.contains("atomic").then(|| buffer_in(t)).flatten();
            stores.entry(f.clone()).or_default().extend(target.into_iter().chain(atomic));
            callees.entry(f.clone()).or_default().extend(calls(t).map(str::to_string));
        }
    }
    loop {
        let mut grew = false;
        for (f, called) in &callees {
            let more: BTreeSet<String> = called.iter().filter(|c| *c != f).filter_map(|c| stores.get(c)).flatten().cloned().collect();
            let own = stores.entry(f.clone()).or_default();
            let before = own.len();
            own.extend(more);
            grew |= own.len() > before;
        }
        if !grew {
            return stores;
        }
    }
}

/// Slang's CUDA emitter can keep `uint v = gBuf[i];` as a pointer
/// (`T * _Sk = (&(globalParams_0->gBuf_0)[i]);`) and dereference it only
/// where `v` is used. If the kernel stores to that buffer in between, the
/// load sees the new value: a silent miscompile Metal and WGSL do not have
/// (it broke prefix_color_tiles_parallel, and the swap of fr_sw_sort). Lists every such
/// read, the stores a called function makes counted.
pub fn deferred_load_hazards(cuda: &str) -> Vec<String> {
    let mut scan = HazardScan {
        lines: cuda.lines().map(str::trim).collect(),
        functions: stores_of_functions(cuda),
        live: Vec::new(),
        found: std::collections::BTreeMap::new(),
    };
    let mut from = 0;
    for (n, line) in cuda.lines().enumerate() {
        if line.starts_with('}') {
            scan.live.clear();
            scan.lines_in(from, n);
            from = n + 1;
        }
    }
    scan.found.into_values().collect()
}

/// The walk of [`deferred_load_hazards`] over a function's lines.
struct HazardScan<'a> {
    lines: Vec<&'a str>,
    functions: std::collections::HashMap<String, std::collections::BTreeSet<String>>,
    /// Pointer temp, its buffer, whether a store to the buffer happened since.
    live: Vec<(String, String, bool)>,
    found: std::collections::BTreeMap<usize, String>,
}

impl HazardScan<'_> {
    /// Lines `from..to` in order; a loop's body twice, for what it reads that its last
    /// round stored.
    fn lines_in(&mut self, from: usize, to: usize) {
        let mut n = from;
        while n < to {
            self.line(n);
            if self.lines[n].starts_with("for(") {
                let end = self.block_end(n + 1, to);
                self.lines_in(n + 1, end);
                self.lines_in(n + 1, end);
                n = end;
            } else {
                n += 1;
            }
        }
    }

    /// Past the block that opens at or after line `from`.
    fn block_end(&self, from: usize, to: usize) -> usize {
        let mut depth = 0;
        for n in from..to {
            let t = self.lines[n];
            let opens = t.matches('{').count() as i32 - t.matches('}').count() as i32;
            depth += opens;
            if depth == 0 && opens < 0 {
                return n + 1;
            }
        }
        to
    }

    fn line(&mut self, n: usize) {
        let t = self.lines[n];
        // What the line reads: all of it but a store's own target.
        let store = assignment(t);
        let read = match store {
            Some((lhs, rhs)) if temp_in(lhs).is_some_and(|p| lhs == format!("*{p}") || lhs.starts_with(&format!("{p}->"))) => rhs,
            _ => t,
        };
        for (p, b, dirty) in self.live.iter_mut() {
            if *dirty && reads_through(read, p) {
                self.found.insert(n, format!("line {}: {p} ({b}) read after a store to {b}", n + 1));
                *dirty = false;
            }
        }
        // `T * _Sk = (&(globalParams_0->gBuf_0)[...]);`
        if let Some((lhs, rhs)) = t.split_once(" = ") {
            if lhs.contains("* _S") && rhs.starts_with("(&(globalParams_0->") {
                if let (Some(p), Some(b)) = (temp_in(lhs), buffer_in(rhs)) {
                    self.live.retain(|(q, _, _)| *q != p);
                    self.live.push((p, b, false));
                }
                return;
            }
        }
        // Stores: an assignment whose target names a buffer or a pointer
        // temp, any atomic on a buffer, and those of the functions it calls.
        let mut stored: Vec<(String, Option<String>)> = Vec::new();
        if t.contains("atomic") {
            stored.extend(buffer_in(t).map(|b| (b, None)));
        }
        if let Some((lhs, _)) = store {
            if let Some(b) = buffer_in(lhs) {
                stored.push((b, None));
            } else if let Some(p) = temp_in(lhs) {
                let b = self.live.iter().find(|(q, _, _)| *q == p).map(|(_, b, _)| b.clone());
                stored.extend(b.map(|b| (b, Some(p))));
            }
        }
        for f in calls(t) {
            stored.extend(self.functions.get(f).into_iter().flatten().map(|b| (b.clone(), None)));
        }
        for (buffer, via) in stored {
            for (p, b, dirty) in self.live.iter_mut() {
                if *b == buffer && via.as_deref() != Some(p.as_str()) {
                    *dirty = true;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::deferred_load_hazards;

    /// Slang 2026.19's output for prefix_color_tiles_parallel before the fix.
    #[test]
    fn flags_read_after_store_through_deferred_pointer() {
        let miscompiled = "extern \"C\" __global__ void k()\n{\n\
            \x20       uint index_0 = color_0 * groups_0 + group_0;\n\
            \x20       uint * _S5 = (&(globalParams_0->gColorOffsets_0)[index_0]);\n\
            \x20       *(&(globalParams_0->gColorOffsets_0)[index_0]) = add_0;\n\
            \x20       uint prefix_0 = add_0 + *_S5;\n}\n";
        assert_eq!(deferred_load_hazards(miscompiled).len(), 1);
    }

    /// Slang 2026.19's output for a swap (`fr_sw_sort`): the read is on a store's line.
    #[test]
    fn flags_a_swap_through_a_deferred_pointer() {
        let swap = "static __device__ void k_body(uint3 rubble_block)\n{\n\
            \x20           float4  * _S26 = (&(globalParams_0->sw_0)[_S25]);\n\
            \x20           *(&(globalParams_0->sw_0)[_S25]) = *(&(globalParams_0->sw_0)[_S27]);\n\
            \x20           *(&(globalParams_0->sw_0)[_S27]) = *_S26;\n}\n";
        assert_eq!(deferred_load_hazards(swap).len(), 1);
    }

    #[test]
    fn flags_a_store_in_a_called_function() {
        let called = "static __device__ void put_0(uint at_0, float4 x_0)\n{\n\
            \x20   *(&(globalParams_0->sw_0)[at_0]) = x_0;\n}\n\
            static __device__ void both_0(uint at_0)\n{\n    put_0(at_0, x_1);\n}\n\
            static __device__ void k_body(uint3 rubble_block)\n{\n\
            \x20   float4  * _S26 = (&(globalParams_0->sw_0)[_S25]);\n\
            \x20   float4  * _S27 = (&(globalParams_0->lp_0)[_S25]);\n\
            \x20   both_0(_S25);\n\
            \x20   float4 y = *_S26 + *_S27;\n}\n";
        assert_eq!(deferred_load_hazards(called), ["line 14: _S26 (sw_0) read after a store to sw_0"]);
    }

    #[test]
    fn flags_a_read_of_what_the_last_round_stored() {
        let round = "static __device__ void k_body(uint3 rubble_block)\n{\n\
            \x20   float4  * _S26 = (&(globalParams_0->sw_0)[_S25]);\n\
            \x20   for(;;)\n    {\n        if(w_1 < 3U)\n        {\n        }\n        else\n        {\n            break;\n        }\n\
            \x20       y_1 = y_1 + *_S26;\n\
            \x20       *(&(globalParams_0->sw_0)[w_1]) = y_1;\n    }\n}\n";
        assert_eq!(deferred_load_hazards(round), ["line 13: _S26 (sw_0) read after a store to sw_0"]);
    }

    #[test]
    fn accepts_load_before_store() {
        let fixed = "extern \"C\" __global__ void k()\n{\n\
            \x20       uint next_0 = add_0 + *(&(globalParams_0->gColorOffsets_0)[index_0]);\n\
            \x20       *(&(globalParams_0->gColorOffsets_0)[index_0]) = add_0;\n\
            \x20       BodyState_0 * _S5 = (&(globalParams_0->gBodies_0)[body_1]);\n\
            \x20       *_S5 = b_3;\n\
            \x20       float y = _S5->position_0.y;\n}\n";
        assert!(deferred_load_hazards(fixed).is_empty());
    }
}
