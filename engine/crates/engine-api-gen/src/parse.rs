//! Reads the API from Rust source: `impl World`'s public methods and the data types their
//! signatures name. A method is bound when every type in its signature maps to a [`Ty`];
//! otherwise it is listed in [`Api::unbound`] with the first reason.

use crate::{Api, Field, Method, Param, Ty, TypeBody, TypeDecl, Unbound, Variant, VariantBody};
use std::collections::{BTreeMap, BTreeSet};
use syn::{Attribute, Fields, FnArg, GenericArgument, ImplItem, Item, PathArguments, Type};

/// What to read.
pub struct Sources<'a> {
    /// `(path for messages, source text)`: every file with `impl World` methods to bind or
    /// data types they use.
    pub files: &'a [(String, String)],
    /// The type the methods belong to (`World`).
    pub receiver: &'a str,
    /// A declaration's name → the name the API exports it under (`pub use ... as`).
    pub exported_as: &'a [(&'a str, &'a str)],
    /// Data types to declare although no bound method names them: what a hand-written
    /// part of a binding returns (a frame's contents).
    pub extra_types: &'a [&'a str],
    /// Methods that stay Rust-only on purpose, each with why. A name, or a pattern
    /// with `*` (`terrain_*`); each must match a method.
    pub rust_only: &'a [(&'a str, &'a str)],
}

/// `Direction` a type travels: into the World (`Deserialize`) or out of it (`Serialize`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Dir {
    In,
    Out,
}

struct Reader<'a> {
    src: &'a Sources<'a>,
    /// Declared structs and enums by their Rust name.
    items: BTreeMap<String, (Item, String)>,
    /// Handle and ticket types (`BodyId`, `RayBatchId`): a number on the wire.
    ids: BTreeSet<String>,
    types: BTreeMap<String, TypeDecl>,
    /// Types being converted (a recursive type would loop).
    open: Vec<String>,
}

pub fn docs(attrs: &[Attribute]) -> Vec<String> {
    attrs
        .iter()
        .filter(|a| a.path().is_ident("doc"))
        .filter_map(|a| match &a.meta {
            syn::Meta::NameValue(nv) => match &nv.value {
                syn::Expr::Lit(syn::ExprLit {
                    lit: syn::Lit::Str(s),
                    ..
                }) => Some(s.value().strip_prefix(' ').map(str::to_owned).unwrap_or(s.value())),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

/// The `key` / `key = "value"` entries of every `#[serde(...)]` attribute.
fn serde(attrs: &[Attribute]) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for a in attrs.iter().filter(|a| a.path().is_ident("serde")) {
        let _ = a.parse_nested_meta(|m| {
            let key = m.path.get_ident().map(|i| i.to_string()).unwrap_or_default();
            let value = match m.value() {
                Ok(v) => v.parse::<syn::LitStr>().map(|s| s.value()).unwrap_or_default(),
                Err(_) => String::new(),
            };
            out.insert(key, value);
            Ok(())
        });
    }
    out
}

fn derives(attrs: &[Attribute]) -> Vec<String> {
    let mut out = Vec::new();
    for a in attrs.iter().filter(|a| a.path().is_ident("derive")) {
        let _ = a.parse_nested_meta(|m| {
            if let Some(last) = m.path.segments.last() {
                out.push(last.ident.to_string());
            }
            Ok(())
        });
    }
    out
}

/// `pattern` is `name`, or matches it with each `*` standing for anything.
fn matches(pattern: &str, name: &str) -> bool {
    let parts: Vec<&str> = pattern.split('*').collect();
    if parts.len() == 1 {
        return pattern == name;
    }
    let (first, last) = (parts[0], parts[parts.len() - 1]);
    if name.len() < first.len() + last.len() || !name.starts_with(first) || !name.ends_with(last) {
        return false;
    }
    let mut rest = &name[first.len()..name.len() - last.len()];
    for mid in &parts[1..parts.len() - 1] {
        match rest.find(mid) {
            Some(at) => rest = &rest[at + mid.len()..],
            None => return false,
        }
    }
    true
}

fn has_cfg(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|a| a.path().is_ident("cfg"))
}

fn lower_first(s: &str) -> String {
    let mut it = s.chars();
    match it.next() {
        Some(f) => f.to_lowercase().chain(it).collect(),
        None => String::new(),
    }
}

impl Api {
    pub fn parse(src: &Sources) -> Result<Api, String> {
        let mut r = Reader {
            src,
            items: BTreeMap::new(),
            ids: BTreeSet::new(),
            types: BTreeMap::new(),
            open: Vec::new(),
        };
        let mut impls = Vec::new();
        for (path, text) in src.files {
            let file = syn::parse_file(text).map_err(|e| format!("{path}: {e}"))?;
            r.collect(&file.items, path, &mut impls);
        }
        let mut api = Api::default();
        let impl_names: Vec<String> = impls.iter().map(|(m, _)| m.sig.ident.to_string()).collect();
        for (method, path) in impls {
            let name = method.sig.ident.to_string();
            if let Some((_, why)) = src.rust_only.iter().find(|(n, _)| matches(n, &name)) {
                api.unbound.push(Unbound {
                    name,
                    reason: (*why).to_owned(),
                    file: path,
                });
                continue;
            }
            match r.method(&method, &path) {
                Ok(m) => api.methods.push(m),
                Err(reason) => api.unbound.push(Unbound {
                    name,
                    reason,
                    file: path,
                }),
            }
        }
        for (pattern, _) in src.rust_only {
            if !impl_names.iter().any(|n| matches(pattern, n)) {
                return Err(format!(
                    "rust_only lists `{pattern}`, which matches no public method of {}",
                    src.receiver
                ));
            }
        }
        let mut seen = BTreeSet::new();
        for m in &api.methods {
            if !seen.insert(m.name.clone()) {
                return Err(format!("{} has two public methods named `{}`", src.receiver, m.name));
            }
        }
        api.methods.sort_by(|a, b| a.name.cmp(&b.name));
        api.unbound.sort_by(|a, b| a.name.cmp(&b.name));
        let mut extra = Vec::new();
        for name in src.extra_types {
            let ty = r.named(name).map_err(|e| format!("extra type `{name}`: {e}"))?;
            r.check(&ty, Dir::Out).map_err(|e| format!("extra type `{name}`: {e}"))?;
            extra.push(ty);
        }
        // Keep only the types a bound method reaches, and the extra ones.
        api.types = r.types;
        let (inputs, mut outputs) = api.reach();
        extra.iter().for_each(|t| api.walk(t, &mut outputs));
        api.types
            .retain(|n, _| inputs.contains(n) || outputs.contains(n));
        Ok(api)
    }
}

impl<'a> Reader<'a> {
    fn collect(&mut self, items: &[Item], path: &str, impls: &mut Vec<(syn::ImplItemFn, String)>) {
        for item in items {
            match item {
                Item::Struct(s) => {
                    // A one-field tuple struct over an integer is a ticket (`RayBatchId(u64)`).
                    if let Fields::Unnamed(u) = &s.fields {
                        if u.unnamed.len() == 1 && s.ident.to_string().ends_with("Id") {
                            self.ids.insert(s.ident.to_string());
                            continue;
                        }
                    }
                    self.items
                        .insert(s.ident.to_string(), (item.clone(), path.to_owned()));
                }
                Item::Enum(e) => {
                    self.items
                        .insert(e.ident.to_string(), (item.clone(), path.to_owned()));
                }
                // `handle!(/** docs */ BodyId);`: a generational handle.
                Item::Macro(m) if m.mac.path.is_ident("handle") => {
                    if let Some(proc) = m.mac.tokens.clone().into_iter().last() {
                        self.ids.insert(proc.to_string());
                    }
                }
                Item::Impl(i) if i.trait_.is_none() => {
                    let on_receiver = matches!(&*i.self_ty, Type::Path(p)
                        if p.path.segments.last().is_some_and(|s| s.ident == self.src.receiver));
                    if !on_receiver || has_cfg(&i.attrs) {
                        continue;
                    }
                    for it in &i.items {
                        if let ImplItem::Fn(f) = it {
                            if matches!(f.vis, syn::Visibility::Public(_)) {
                                impls.push((f.clone(), path.to_owned()));
                            }
                        }
                    }
                }
                Item::Mod(m) => {
                    if let Some((_, inner)) = &m.content {
                        if !has_cfg(&m.attrs) {
                            self.collect(inner, path, impls);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn method(&mut self, f: &syn::ImplItemFn, path: &str) -> Result<Method, String> {
        if has_cfg(&f.attrs) {
            return Err("only in some builds (`#[cfg]`)".into());
        }
        if f.attrs.iter().any(|a| a.path().is_ident("doc") && a.meta.require_list().is_ok()) {
            return Err("hidden (`#[doc(hidden)]`)".into());
        }
        let sig = &f.sig;
        if !sig.generics.params.is_empty() {
            return Err("generic".into());
        }
        if sig.asyncness.is_some() {
            return Err("async".into());
        }
        let mut inputs = sig.inputs.iter();
        let mutates = match inputs.next() {
            Some(FnArg::Receiver(r)) if r.reference.is_some() => r.mutability.is_some(),
            _ => return Err("not a method of a world (no `&self`)".into()),
        };
        let mut params = Vec::new();
        for arg in inputs {
            let FnArg::Typed(t) = arg else { unreachable!() };
            let syn::Pat::Ident(id) = &*t.pat else {
                return Err("a parameter is a pattern".into());
            };
            let name = id.ident.to_string();
            let by_ref = matches!(&*t.ty, Type::Reference(_));
            if matches!(&*t.ty, Type::Reference(r) if r.mutability.is_some()) {
                return Err(format!("`{name}` is a `&mut` parameter"));
            }
            let ty = self.ty(&t.ty).map_err(|e| format!("`{name}`: {e}"))?;
            self.check(&ty, Dir::In).map_err(|e| format!("`{name}`: {e}"))?;
            params.push(Param { name, ty, by_ref });
        }
        let (ret, fallible) = match &sig.output {
            syn::ReturnType::Default => (Ty::Unit, false),
            syn::ReturnType::Type(_, t) => match result_of(t) {
                Some(inner) => (self.ty(inner).map_err(|e| format!("result: {e}"))?, true),
                None => (self.ty(t).map_err(|e| format!("result: {e}"))?, false),
            },
        };
        self.check(&ret, Dir::Out).map_err(|e| format!("result: {e}"))?;
        Ok(Method {
            name: sig.ident.to_string(),
            docs: docs(&f.attrs),
            mutates,
            params,
            ret,
            fallible,
            file: path.to_owned(),
        })
    }

    fn ty(&mut self, t: &Type) -> Result<Ty, String> {
        match t {
            Type::Reference(r) => match &*r.elem {
                Type::Slice(s) => Ok(Ty::List(Box::new(self.ty(&s.elem)?))),
                Type::Path(p) if p.path.is_ident("str") => Ok(Ty::Str),
                inner => self.ty(inner),
            },
            Type::Paren(p) => self.ty(&p.elem),
            Type::Tuple(t) if t.elems.is_empty() => Ok(Ty::Unit),
            Type::Tuple(t) => Ok(Ty::Tuple(
                t.elems.iter().map(|e| self.ty(e)).collect::<Result<_, _>>()?,
            )),
            Type::Array(a) => {
                let syn::Expr::Lit(syn::ExprLit {
                    lit: syn::Lit::Int(n),
                    ..
                }) = &a.len
                else {
                    return Err("an array whose length is not a literal".into());
                };
                let n = n.base10_parse::<usize>().map_err(|e| e.to_string())?;
                Ok(Ty::Array(Box::new(self.ty(&a.elem)?), n))
            }
            Type::Path(p) if p.qself.is_none() => {
                let seg = p.path.segments.last().ok_or("an empty path")?;
                let name = seg.ident.to_string();
                let arg = |n: usize| -> Result<&Type, String> {
                    let PathArguments::AngleBracketed(a) = &seg.arguments else {
                        return Err(format!("`{name}` without its type argument"));
                    };
                    match a.args.iter().nth(n) {
                        Some(GenericArgument::Type(t)) => Ok(t),
                        _ => Err(format!("`{name}` without its type argument")),
                    }
                };
                Ok(match name.as_str() {
                    "bool" => Ty::Bool,
                    "f32" => Ty::Float("f32"),
                    "f64" => Ty::Float("f64"),
                    "u8" => Ty::Int("u8"),
                    "u16" => Ty::Int("u16"),
                    "u32" => Ty::Int("u32"),
                    "i8" => Ty::Int("i8"),
                    "i16" => Ty::Int("i16"),
                    "i32" => Ty::Int("i32"),
                    "u64" => Ty::Big("u64"),
                    "usize" => Ty::Big("usize"),
                    "String" => Ty::Str,
                    "Option" => Ty::Option(Box::new(self.ty(arg(0)?)?)),
                    "Vec" => Ty::List(Box::new(self.ty(arg(0)?)?)),
                    _ if self.ids.contains(&name) => Ty::Id(name),
                    _ => {
                        if !matches!(seg.arguments, PathArguments::None) {
                            return Err(format!("`{name}<..>` has no mapping"));
                        }
                        self.named(&name)?
                    }
                })
            }
            _ => Err("a type with no mapping (a closure, trait object or pointer)".into()),
        }
    }

    /// The name a declaration is exported under.
    fn exported(&self, name: &str) -> String {
        self.src
            .exported_as
            .iter()
            .find(|(decl, _)| *decl == name)
            .map_or(name, |(_, public)| public)
            .to_owned()
    }

    fn named(&mut self, rust_name: &str) -> Result<Ty, String> {
        let public = self.exported(rust_name);
        if self.types.contains_key(&public) || self.open.iter().any(|n| n == &public) {
            return Ok(Ty::Named(public));
        }
        let Some((item, _)) = self.items.get(rust_name).cloned() else {
            return Err(format!("`{rust_name}` is not a type of the API sources"));
        };
        self.open.push(public.clone());
        let decl = self.decl(&public, &item);
        self.open.pop();
        self.types.insert(public.clone(), decl?);
        Ok(Ty::Named(public))
    }

    fn decl(&mut self, public: &str, item: &Item) -> Result<TypeDecl, String> {
        let (attrs, ident) = match item {
            Item::Struct(s) => (&s.attrs, &s.ident),
            Item::Enum(e) => (&e.attrs, &e.ident),
            _ => unreachable!(),
        };
        let derived = derives(attrs);
        let input = derived.iter().any(|d| d == "Deserialize");
        let output = derived.iter().any(|d| d == "Serialize");
        if !input && !output {
            return Err(format!("`{ident}` has no serde derive (it cannot cross a binding as data)"));
        }
        let s = serde(attrs);
        // A type that crosses as another (`#[serde(try_from = "Wire", into = "Wire")]`) has
        // that type's shape.
        if let Some(wire) = s.get("try_from").or(s.get("from")).or(s.get("into")) {
            let Some((wire_item, _)) = self.items.get(wire).cloned() else {
                return Err(format!("`{ident}` crosses as `{wire}`, which is not in the API sources"));
            };
            let mut d = self.decl(public, &wire_item)?;
            d.docs = docs(attrs);
            d.input = input && (s.contains_key("try_from") || s.contains_key("from"));
            d.output = output && s.contains_key("into");
            return Ok(d);
        }
        let camel = s.get("rename_all").is_some_and(|v| v == "camelCase");
        let need_camel = |what: &str| -> Result<(), String> {
            if camel {
                Ok(())
            } else {
                Err(format!("`{ident}` needs `#[serde(rename_all = \"camelCase\")]` ({what})"))
            }
        };
        if input && !s.contains_key("deny_unknown_fields") {
            let unit_only = matches!(item, Item::Enum(e) if e.variants.iter().all(|v| matches!(v.fields, Fields::Unit)));
            if !unit_only {
                return Err(format!(
                    "`{ident}` needs `#[serde(deny_unknown_fields)]`: an unknown field is an error, never ignored"
                ));
            }
        }
        let body = match item {
            Item::Struct(st) => {
                let Fields::Named(named) = &st.fields else {
                    return Err(format!("`{ident}` is not a struct with named fields"));
                };
                need_camel("field names are camelCase in every binding")?;
                TypeBody::Struct(self.fields(&named.named, s.contains_key("default"))?)
            }
            Item::Enum(en) => {
                need_camel("variant names are camelCase in every binding")?;
                let unit_only = en.variants.iter().all(|v| matches!(v.fields, Fields::Unit));
                if !unit_only {
                    if s.get("tag").map(String::as_str) != Some("type") {
                        return Err(format!("`{ident}` needs `#[serde(tag = \"type\")]`"));
                    }
                    if !s.get("rename_all_fields").is_some_and(|v| v == "camelCase") {
                        return Err(format!(
                            "`{ident}` needs `#[serde(rename_all_fields = \"camelCase\")]`"
                        ));
                    }
                }
                let mut variants = Vec::new();
                for v in &en.variants {
                    let vs = serde(&v.attrs);
                    if vs.contains_key("skip") {
                        continue;
                    }
                    let body = match &v.fields {
                        Fields::Unit => VariantBody::Unit,
                        Fields::Named(n) => VariantBody::Fields(self.fields(&n.named, false)?),
                        Fields::Unnamed(u) if u.unnamed.len() == 1 => {
                            VariantBody::Newtype(self.ty(&u.unnamed[0].ty)?)
                        }
                        Fields::Unnamed(_) => {
                            return Err(format!("`{ident}::{}` is a tuple variant", v.ident))
                        }
                    };
                    variants.push(Variant {
                        name: v.ident.to_string(),
                        wire: vs
                            .get("rename")
                            .cloned()
                            .unwrap_or_else(|| lower_first(&v.ident.to_string())),
                        docs: docs(&v.attrs),
                        body,
                    });
                }
                if unit_only {
                    TypeBody::Choice(variants)
                } else {
                    TypeBody::Union(variants)
                }
            }
            _ => unreachable!(),
        };
        Ok(TypeDecl {
            name: public.to_owned(),
            docs: docs(attrs),
            body,
            input,
            output,
        })
    }

    fn fields(
        &mut self,
        named: &syn::punctuated::Punctuated<syn::Field, syn::Token![,]>,
        all_default: bool,
    ) -> Result<Vec<Field>, String> {
        let mut out = Vec::new();
        for f in named {
            let s = serde(&f.attrs);
            if s.contains_key("skip") {
                continue;
            }
            let name = f.ident.as_ref().expect("named").to_string();
            let ty = self.ty(&f.ty).map_err(|e| format!("field `{name}`: {e}"))?;
            // A handle has no meaningful default: a definition must name its bodies.
            let optional = matches!(ty, Ty::Option(_))
                || ((all_default || s.contains_key("default")) && !self.required(&ty));
            out.push(Field {
                wire: s
                    .get("rename")
                    .cloned()
                    .unwrap_or_else(|| crate::names::camel(&name)),
                name,
                docs: docs(&f.attrs),
                ty,
                optional,
            });
        }
        Ok(out)
    }

    /// A value of `ty` must be given: it is a handle, or a struct with a field that must
    /// be (a joint's `base` names its bodies).
    fn required(&self, ty: &Ty) -> bool {
        match ty {
            Ty::Id(_) => true,
            Ty::Named(n) => matches!(self.types.get(n), Some(TypeDecl { body: TypeBody::Struct(fs), .. })
                if fs.iter().any(|f| !f.optional)),
            _ => false,
        }
    }

    /// Every named type under `ty` can travel in direction `dir`.
    fn check(&self, ty: &Ty, dir: Dir) -> Result<(), String> {
        let mut seen = BTreeSet::new();
        self.check_in(ty, dir, &mut seen)
    }

    fn check_in(&self, ty: &Ty, dir: Dir, seen: &mut BTreeSet<String>) -> Result<(), String> {
        match ty {
            Ty::Named(n) => {
                if !seen.insert(n.clone()) {
                    return Ok(());
                }
                let Some(d) = self.types.get(n) else {
                    return Ok(());
                };
                match dir {
                    Dir::In if !d.input => {
                        return Err(format!("`{n}` does not derive `Deserialize` (it cannot be given to the World)"))
                    }
                    Dir::Out if !d.output => {
                        return Err(format!("`{n}` does not derive `Serialize` (the World cannot return it)"))
                    }
                    _ => {}
                }
                let fields = |fs: &[Field], seen: &mut BTreeSet<String>| {
                    fs.iter().try_for_each(|f| self.check_in(&f.ty, dir, seen))
                };
                match &d.body {
                    TypeBody::Struct(fs) => fields(fs, seen),
                    TypeBody::Choice(_) => Ok(()),
                    TypeBody::Union(vs) => vs.iter().try_for_each(|v| match &v.body {
                        VariantBody::Unit => Ok(()),
                        VariantBody::Fields(fs) => fields(fs, seen),
                        VariantBody::Newtype(t) => self.check_in(t, dir, seen),
                    }),
                }
            }
            Ty::Array(t, _) | Ty::List(t) | Ty::Option(t) => self.check_in(t, dir, seen),
            Ty::Tuple(ts) => ts.iter().try_for_each(|t| self.check_in(t, dir, seen)),
            _ => Ok(()),
        }
    }
}

/// `anyhow::Result<T>` / `Result<T>` → `T`.
fn result_of(t: &Type) -> Option<&Type> {
    let Type::Path(p) = t else { return None };
    let seg = p.path.segments.last()?;
    if seg.ident != "Result" {
        return None;
    }
    let PathArguments::AngleBracketed(a) = &seg.arguments else {
        return None;
    };
    match a.args.first()? {
        GenericArgument::Type(t) => Some(t),
        _ => None,
    }
}
