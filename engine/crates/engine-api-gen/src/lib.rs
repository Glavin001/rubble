//! Rubble's bindings, generated from the Rust `World` (engine/docs/unified-bindings.md).
//!
//! The source of truth is the Rust code itself: every `pub fn` of `impl World` in the
//! files given to [`Api::parse`], and the data types their signatures name. There is no
//! second table to keep in step. From that this crate writes
//!
//! - the wasm methods of `WebWorld` ([`wasm::glue`]),
//! - the TypeScript declarations ([`ts::declarations`]),
//! - the C++ wrapper over the C ABI ([`cxx::header`], from engine-ffi's `extern "C"`
//!   functions),
//! - the API reference ([`reference::markdown`]): every operation's name in each language
//!   and, for a method no binding has yet, why.
//!
//! The generated files are checked in; this crate's `tests/current.rs` fails when
//! one is stale and rewrites them with `BLESS=1`. Nothing depends on this crate at build
//! time.
//!
//! What a binding can carry is the [`Ty`] a Rust type maps to ([`parse`]). A method whose
//! signature names a type outside that set is not bound and is listed with the reason;
//! it becomes bound by giving its types serde derives (data) or a mapping here.

pub mod cxx;
pub mod names;
pub mod parse;
pub mod reference;
pub mod repo;
pub mod ts;
pub mod wasm;

use std::collections::BTreeMap;

/// A type as a binding sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ty {
    Unit,
    Bool,
    /// `f32`, `f64`.
    Float(&'static str),
    /// `u8`..`u32`, `i8`..`i32`: exact as a JavaScript number.
    Int(&'static str),
    /// `u64`, `usize`: a JavaScript number (handles and counts stay below 2^53).
    Big(&'static str),
    /// `&str`, `String`.
    Str,
    /// A generational handle (`BodyId`, `ShapeId`, `JointId`) or a ticket (`RayBatchId`).
    Id(String),
    /// `[T; N]` of numbers: `[f32; 3]` is a `Vec3`, `[f32; 4]` a `Vec4` (a `Quat` when it
    /// is a rotation).
    Array(Box<Ty>, usize),
    /// `&[T]`, `Vec<T>`.
    List(Box<Ty>),
    Option(Box<Ty>),
    Tuple(Vec<Ty>),
    /// A data type declared in the sources ([`TypeDecl`]): crosses as a plain object.
    Named(String),
}

/// One parameter of a method.
#[derive(Clone, Debug)]
pub struct Param {
    pub name: String,
    pub ty: Ty,
    /// The Rust method takes it by reference (`&BodyDef`, `&[RayInput]`).
    pub by_ref: bool,
}

/// One public method of `World`.
#[derive(Clone, Debug)]
pub struct Method {
    /// The Rust name (`body_set_transform`).
    pub name: String,
    pub docs: Vec<String>,
    /// `&mut self`.
    pub mutates: bool,
    pub params: Vec<Param>,
    pub ret: Ty,
    /// Returns `anyhow::Result<ret>`.
    pub fallible: bool,
    /// The source file it was read from (relative, for the reference).
    pub file: String,
}

/// A public method no binding can carry yet, and why.
#[derive(Clone, Debug)]
pub struct Unbound {
    pub name: String,
    pub reason: String,
    pub file: String,
}

/// A field of a struct or of an enum's struct variant.
#[derive(Clone, Debug)]
pub struct Field {
    /// The Rust name.
    pub name: String,
    /// Its name on the wire (camelCase, or serde's `rename`).
    pub wire: String,
    pub docs: Vec<String>,
    pub ty: Ty,
    /// May be left out of an input (a serde default, or an `Option`).
    pub optional: bool,
}

#[derive(Clone, Debug)]
pub enum VariantBody {
    Unit,
    /// `Variant { fields }`.
    Fields(Vec<Field>),
    /// `Variant(Type)`: the type's own fields beside the tag.
    Newtype(Ty),
}

#[derive(Clone, Debug)]
pub struct Variant {
    pub name: String,
    pub wire: String,
    pub docs: Vec<String>,
    pub body: VariantBody,
}

#[derive(Clone, Debug)]
pub enum TypeBody {
    Struct(Vec<Field>),
    /// Unit variants only: a string on the wire.
    Choice(Vec<Variant>),
    /// Variants with data: an object with a `type` tag.
    Union(Vec<Variant>),
}

/// A data type that crosses a binding as a plain object (serde).
#[derive(Clone, Debug)]
pub struct TypeDecl {
    pub name: String,
    pub docs: Vec<String>,
    pub body: TypeBody,
    /// Derives `Deserialize`: it can be given to the World.
    pub input: bool,
    /// Derives `Serialize`: the World can return it.
    pub output: bool,
}

/// The World's API as read from its sources.
#[derive(Clone, Debug, Default)]
pub struct Api {
    pub methods: Vec<Method>,
    pub unbound: Vec<Unbound>,
    /// Every data type a bound method reaches, by name.
    pub types: BTreeMap<String, TypeDecl>,
}

impl Api {
    /// The types reachable from the bound methods' parameters (`inputs`) and results
    /// (`outputs`), each in declaration-friendly (name) order.
    pub fn reach(&self) -> (Vec<String>, Vec<String>) {
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        for m in &self.methods {
            for p in &m.params {
                self.walk(&p.ty, &mut inputs);
            }
            self.walk(&m.ret, &mut outputs);
        }
        inputs.sort();
        outputs.sort();
        (inputs, outputs)
    }

    pub(crate) fn walk(&self, ty: &Ty, seen: &mut Vec<String>) {
        match ty {
            Ty::Named(n) => {
                if seen.contains(n) {
                    return;
                }
                seen.push(n.clone());
                let Some(decl) = self.types.get(n) else {
                    return;
                };
                let fields = |fs: &[Field], seen: &mut Vec<String>| {
                    for f in fs {
                        self.walk(&f.ty, seen);
                    }
                };
                match &decl.body {
                    TypeBody::Struct(fs) => fields(fs, seen),
                    TypeBody::Choice(_) => {}
                    TypeBody::Union(vs) => {
                        for v in vs {
                            match &v.body {
                                VariantBody::Unit => {}
                                VariantBody::Fields(fs) => fields(fs, seen),
                                VariantBody::Newtype(t) => self.walk(t, seen),
                            }
                        }
                    }
                }
            }
            Ty::Array(t, _) | Ty::List(t) | Ty::Option(t) => self.walk(t, seen),
            Ty::Tuple(ts) => ts.iter().for_each(|t| self.walk(t, seen)),
            _ => {}
        }
    }
}
