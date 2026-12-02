//! The TypeScript declarations: every data type a bound method reaches, and `WorldApi`,
//! the methods themselves with their documentation. The wasm module's own declarations
//! (wasm-bindgen's) carry the same types through `unchecked_param_type`.

use crate::names::camel;
use crate::{Api, Field, Method, Ty, TypeBody, TypeDecl, VariantBody};
use std::collections::BTreeSet;

/// Where a type is written: it decides optional fields and typed arrays.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Pos {
    /// A method's parameter (typed arrays are accepted for lists of numbers).
    Param,
    /// A method's result.
    Result,
    /// A field of a data type.
    Field,
}

fn jsdoc(docs: &[String], indent: &str, out: &mut String) {
    if docs.is_empty() {
        return;
    }
    if let [one] = docs {
        out.push_str(&format!("{indent}/** {} */\n", one.replace("*/", "*\\/")));
        return;
    }
    out.push_str(indent);
    out.push_str("/**\n");
    for d in docs {
        out.push_str(indent);
        out.push_str(" *");
        if !d.is_empty() {
            out.push(' ');
            out.push_str(&d.replace("*/", "*\\/"));
        }
        out.push('\n');
    }
    out.push_str(indent);
    out.push_str(" */\n");
}

/// Whether `name` holds a rotation (a `[f32; 4]` there is a quaternion).
fn is_rotation(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.contains("rotation") || n.contains("quat") || n.contains("orientation")
}

/// The TypeScript of `ty` written at `pos`; `name` is the parameter or field it is for.
pub fn ty(api: &Api, t: &Ty, pos: Pos, name: &str) -> String {
    match t {
        Ty::Unit => "void".into(),
        Ty::Bool => "boolean".into(),
        Ty::Float(_) | Ty::Int(_) | Ty::Big(_) => "number".into(),
        Ty::Str => "string".into(),
        Ty::Id(n) => n.clone(),
        Ty::Array(inner, n) => match (&**inner, n) {
            (Ty::Float(_), 3) => "Vec3".into(),
            (Ty::Float(_), 4) if is_rotation(name) => "Quat".into(),
            (Ty::Float(_), 4) => "Vec4".into(),
            (_, n) if *n <= 4 => {
                let one = ty(api, inner, Pos::Field, name);
                format!("[{}]", vec![one; *n].join(", "))
            }
            _ => format!("{}[]", ty(api, inner, Pos::Field, name)),
        },
        Ty::List(inner) => match (&**inner, pos) {
            (Ty::Float(_), Pos::Param) => "Float32Array | number[]".into(),
            (Ty::Float(_), Pos::Result) => "Float32Array".into(),
            (Ty::Int("u32"), Pos::Param) => "Uint32Array | number[]".into(),
            (Ty::Int("u32"), Pos::Result) => "Uint32Array".into(),
            _ => {
                let one = ty(api, inner, if pos == Pos::Param { Pos::Field } else { pos }, name);
                if one.contains(' ') {
                    format!("Array<{one}>")
                } else {
                    format!("{one}[]")
                }
            }
        },
        Ty::Option(inner) => format!("{} | null", ty(api, inner, pos, name)),
        Ty::Tuple(ts) => format!(
            "[{}]",
            ts.iter()
                .map(|t| ty(api, t, Pos::Field, name))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        // A result has every field: the optional ones are only optional to give.
        Ty::Named(n) if pos == Pos::Result && has_optional(api, n) => format!("Required<{n}>"),
        Ty::Named(n) => n.clone(),
    }
}

fn has_optional(api: &Api, name: &str) -> bool {
    matches!(api.types.get(name), Some(TypeDecl { body: TypeBody::Struct(fs), .. }) if fs.iter().any(|f| f.optional))
}

fn field(api: &Api, f: &Field, decl_is_input: bool, indent: &str, out: &mut String) {
    jsdoc(&f.docs, indent, out);
    // In a type the World only returns, every field is present.
    let optional = f.optional && decl_is_input;
    let pos = if decl_is_input { Pos::Field } else { Pos::Result };
    out.push_str(&format!(
        "{indent}{}{}: {};\n",
        f.wire,
        if optional { "?" } else { "" },
        ty(api, &f.ty, pos, &f.name)
    ));
}

fn declare(api: &Api, d: &TypeDecl, out: &mut String) {
    jsdoc(&d.docs, "", out);
    match &d.body {
        TypeBody::Struct(fields) => {
            out.push_str(&format!("export interface {} {{\n", d.name));
            for f in fields {
                field(api, f, d.input, "  ", out);
            }
            out.push_str("}\n");
        }
        TypeBody::Choice(variants) => {
            out.push_str(&format!("export type {} =\n", d.name));
            for v in variants {
                jsdoc(&v.docs, "  ", out);
                out.push_str(&format!("  | '{}'\n", v.wire));
            }
            out.pop();
            out.push_str(";\n");
        }
        TypeBody::Union(variants) => {
            out.push_str(&format!("export type {} =\n", d.name));
            for v in variants {
                jsdoc(&v.docs, "  ", out);
                match &v.body {
                    VariantBody::Unit => out.push_str(&format!("  | {{ type: '{}' }}\n", v.wire)),
                    VariantBody::Newtype(t) => out.push_str(&format!(
                        "  | ({{ type: '{}' }} & {})\n",
                        v.wire,
                        ty(api, t, Pos::Field, "")
                    )),
                    VariantBody::Fields(fields) => {
                        out.push_str(&format!("  | {{\n      type: '{}';\n", v.wire));
                        for f in fields {
                            field(api, f, d.input, "      ", out);
                        }
                        out.push_str("    }\n");
                    }
                }
            }
            out.pop();
            out.push_str(";\n");
        }
    }
}

fn ids(api: &Api) -> BTreeSet<String> {
    fn walk(t: &Ty, out: &mut BTreeSet<String>) {
        match t {
            Ty::Id(n) => {
                out.insert(n.clone());
            }
            Ty::Array(t, _) | Ty::List(t) | Ty::Option(t) => walk(t, out),
            Ty::Tuple(ts) => ts.iter().for_each(|t| walk(t, out)),
            _ => {}
        }
    }
    let mut out = BTreeSet::new();
    for m in &api.methods {
        m.params.iter().for_each(|p| walk(&p.ty, &mut out));
        walk(&m.ret, &mut out);
    }
    for d in api.types.values() {
        let mut fields = |fs: &[Field]| fs.iter().for_each(|f| walk(&f.ty, &mut out));
        match &d.body {
            TypeBody::Struct(fs) => fields(fs),
            TypeBody::Choice(_) => {}
            TypeBody::Union(vs) => {
                for v in vs {
                    if let VariantBody::Fields(fs) = &v.body {
                        fields(fs);
                    }
                }
            }
        }
    }
    out
}

/// A method as TypeScript sees it: `name(params): result`.
pub fn signature(api: &Api, m: &Method) -> String {
    let params = m
        .params
        .iter()
        .map(|p| format!("{}: {}", camel(&p.name), ty(api, &p.ty, Pos::Param, &p.name)))
        .collect::<Vec<_>>()
        .join(", ");
    format!("{}({params}): {}", camel(&m.name), ty(api, &m.ret, Pos::Result, &m.name))
}

/// The whole declarations file. `methods` are the ones to list in `WorldApi` (every bound
/// method the generated wasm glue carries).
pub fn declarations(api: &Api, methods: &[&Method], header: &str) -> String {
    let mut out = String::from(header);
    out.push_str(
        "\n/** Three numbers: x, y, z (metres, Y up, unless the field says otherwise). */\n\
         export type Vec3 = [number, number, number];\n\
         /** Four numbers. */\n\
         export type Vec4 = [number, number, number, number];\n\
         /** A rotation as a unit quaternion: x, y, z, w. */\n\
         export type Quat = [number, number, number, number];\n",
    );
    for id in ids(api) {
        out.push_str(&format!(
            "/** An opaque handle: keep it, compare it, pass it back. 0 is null. */\n\
             export type {id} = number & {{ readonly __rubble: '{id}' }};\n"
        ));
    }
    for d in api.types.values() {
        out.push('\n');
        declare(api, d, &mut out);
    }
    out.push_str(
        "\n/**\n * The World's methods (generated from the Rust `World`; the wasm module's `WebWorld`\n \
         * has every one of them). A method that fails throws an `Error` whose `code` is\n \
         * `'unsupported'`, `'staleHandle'`, `'invalid'` (an argument did not read as its type) or\n * `'error'`.\n */\nexport interface WorldApi {\n",
    );
    for m in methods {
        jsdoc(&m.docs, "  ", &mut out);
        out.push_str(&format!("  {};\n", signature(api, m)));
    }
    out.push_str("}\n");
    out
}
