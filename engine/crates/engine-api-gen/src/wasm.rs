//! The wasm glue: one `#[wasm_bindgen]` method of `WebWorld` per bound World method. Each
//! converts its arguments, calls the World and converts the result, and does nothing else
//! (engine-world-wasm's `api` module holds the conversions).
//!
//! On the wire: handles are numbers, `[f32; N]` parameters are number arrays (plain or
//! typed), lists of numbers are typed arrays, and every data type is a plain object read
//! through serde (strict: an unknown field is an error).

use crate::names::camel;
use crate::ts::{self, Pos};
use crate::{Api, Method, Param, Ty};

/// How a type crosses as a wasm-bindgen parameter or result.
enum Wire {
    /// The Rust type wasm-bindgen takes as is (`bool`, `f32`, `u32`).
    Native(&'static str),
    /// `f64` for an integer too wide for wasm-bindgen's numbers (`u64`, `usize`).
    Big(&'static str),
    Str,
    Id(String),
    /// `&[f32]` checked to be `N` long.
    Floats(usize),
    /// `&[f32]` / `&[u32]` of any length.
    Slice(&'static str),
    Ids(String),
    /// A `JsValue` read or written through serde.
    Data,
    Unit,
}

fn wire(t: &Ty) -> Wire {
    match t {
        Ty::Unit => Wire::Unit,
        Ty::Bool => Wire::Native("bool"),
        Ty::Float(n) | Ty::Int(n) => Wire::Native(n),
        Ty::Big(n) => Wire::Big(n),
        Ty::Str => Wire::Str,
        Ty::Id(n) => Wire::Id(n.clone()),
        Ty::Array(inner, n) if matches!(**inner, Ty::Float("f32")) => Wire::Floats(*n),
        Ty::List(inner) => match &**inner {
            Ty::Float("f32") => Wire::Slice("f32"),
            Ty::Int("u32") => Wire::Slice("u32"),
            Ty::Id(n) => Wire::Ids(n.clone()),
            _ => Wire::Data,
        },
        _ => Wire::Data,
    }
}

/// The Rust type of `t` as the World declares it (for a serde read).
fn rust(t: &Ty) -> String {
    match t {
        Ty::Unit => "()".into(),
        Ty::Bool => "bool".into(),
        Ty::Float(n) | Ty::Int(n) | Ty::Big(n) => (*n).into(),
        Ty::Str => "String".into(),
        Ty::Id(n) | Ty::Named(n) => format!("rubble::{n}"),
        Ty::Array(inner, n) => format!("[{}; {n}]", rust(inner)),
        Ty::List(inner) => format!("Vec<{}>", rust(inner)),
        Ty::Option(inner) => format!("Option<{}>", rust(inner)),
        Ty::Tuple(ts) => format!("({},)", ts.iter().map(rust).collect::<Vec<_>>().join(", ")),
    }
}

fn param(api: &Api, p: &Param, decl: &mut Vec<String>, lets: &mut Vec<String>, args: &mut Vec<String>) {
    let n = &p.name;
    // Its JavaScript name, and its TypeScript where wasm-bindgen cannot tell.
    let attr = |with_type: bool| {
        let mut parts = Vec::new();
        if camel(n) != *n {
            parts.push(format!("js_name = {}", camel(n)));
        }
        if with_type {
            parts.push(format!("unchecked_param_type = \"{}\"", ts::ty(api, &p.ty, Pos::Param, n)));
        }
        if parts.is_empty() {
            String::new()
        } else {
            format!("#[wasm_bindgen({})] ", parts.join(", "))
        }
    };
    let (typed, plain) = (attr(true), attr(false));
    let r = if p.by_ref { "&" } else { "" };
    match wire(&p.ty) {
        Wire::Native(t) => {
            decl.push(format!("{plain}{n}: {t}"));
            args.push(n.clone());
        }
        Wire::Big(t) => {
            decl.push(format!("{plain}{n}: f64"));
            args.push(format!("{n} as {t}"));
        }
        Wire::Str => {
            decl.push(format!("{plain}{n}: &str"));
            args.push(if p.by_ref { n.clone() } else { format!("{n}.to_owned()") });
        }
        Wire::Id(id) => {
            decl.push(format!("{typed}{n}: f64"));
            args.push(format!("rubble::{id}::from_bits(api::bits({n}))"));
        }
        Wire::Floats(len) => {
            decl.push(format!("{typed}{n}: &[f32]"));
            lets.push(format!("let {n}: [f32; {len}] = api::floats(\"{n}\", {n})?;"));
            args.push(format!("{r}{n}"));
        }
        Wire::Slice(t) => {
            decl.push(format!("{plain}{n}: &[{t}]"));
            args.push(n.clone());
        }
        Wire::Ids(id) => {
            decl.push(format!("{typed}{n}: &[f64]"));
            lets.push(format!(
                "let {n}: Vec<rubble::{id}> = {n}.iter().map(|h| rubble::{id}::from_bits(api::bits(*h))).collect();"
            ));
            args.push(format!("{r}{n}"));
        }
        Wire::Data => {
            decl.push(format!("{typed}{n}: JsValue"));
            lets.push(format!("let {n}: {} = api::from_js(\"{n}\", {n})?;", rust(&p.ty)));
            args.push(format!("{r}{n}"));
        }
        Wire::Unit => unreachable!("a unit parameter"),
    }
}

/// `(the wasm result type, the expression that turns the World's result `r` into it, its
/// TypeScript when wasm-bindgen cannot tell)`.
fn result(api: &Api, m: &Method) -> (String, String, Option<String>) {
    let typed = Some(ts::ty(api, &m.ret, Pos::Result, &m.name));
    match wire(&m.ret) {
        Wire::Unit => ("()".into(), "r".into(), None),
        Wire::Native(t) => (t.into(), "r".into(), None),
        Wire::Big(_) => ("f64".into(), "r as f64".into(), None),
        Wire::Str => ("String".into(), "r.into()".into(), None),
        Wire::Id(_) => ("f64".into(), "api::handle(r.to_bits())".into(), typed),
        Wire::Floats(_) => ("JsValue".into(), "api::numbers(&r)".into(), typed),
        Wire::Slice(t) => (format!("Vec<{t}>"), "r.into()".into(), None),
        Wire::Ids(_) => (
            "JsValue".into(),
            "api::handles(r.iter().map(|h| h.to_bits()))".into(),
            typed,
        ),
        Wire::Data => ("JsValue".into(), "api::to_js(&r)?".into(), typed),
    }
}

fn method(api: &Api, m: &Method, out: &mut String) {
    for d in &m.docs {
        out.push_str(&format!("    ///{}{d}\n", if d.is_empty() { "" } else { " " }));
    }
    let (mut decl, mut lets, mut args) = (Vec::new(), Vec::new(), Vec::new());
    for p in &m.params {
        param(api, p, &mut decl, &mut lets, &mut args);
    }
    let (ret, convert, typed) = result(api, m);
    let typed = typed.map_or(String::new(), |t| format!(", unchecked_return_type = \"{t}\""));
    out.push_str(&format!("    #[wasm_bindgen(js_name = {}{typed})]\n", camel(&m.name)));
    let receiver = if m.mutates { "&mut self" } else { "&self" };
    let params = decl.iter().map(|d| format!(", {d}")).collect::<String>();
    out.push_str(&format!(
        "    pub fn {}({receiver}{params}) -> Result<{ret}, JsValue> {{\n",
        m.name
    ));
    for l in &lets {
        out.push_str(&format!("        {l}\n"));
    }
    let call = format!("self.world.{}({})", m.name, args.join(", "));
    let call = if m.fallible { format!("api::res({call})?") } else { call };
    if convert == "r" {
        out.push_str(&format!("        Ok({call})\n"));
    } else {
        out.push_str(&format!("        let r = {call};\n        Ok({convert})\n"));
    }
    out.push_str("    }\n");
}

/// The generated module: `impl WebWorld` with every method in `methods`.
pub fn glue(api: &Api, methods: &[&Method], header: &str) -> String {
    let mut out = String::from(header);
    out.push_str(
        "\nuse crate::{api, WebWorld};\nuse wasm_bindgen::prelude::*;\n\n#[wasm_bindgen]\n#[allow(clippy::too_many_arguments, clippy::useless_conversion, clippy::unit_arg, clippy::needless_question_mark)]\nimpl WebWorld {\n",
    );
    for (i, m) in methods.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        method(api, m, &mut out);
    }
    out.push_str("}\n");
    out
}
