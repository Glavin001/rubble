# engine-api-gen

Writes Rubble's bindings from the Rust `World`, so a method is declared once. A
development tool: it depends on `syn` only, nothing depends on it, and it runs as a test.
The plan and status are in [`engine/docs/unified-bindings.md`](../../docs/unified-bindings.md).

## What it reads

- every `pub fn` of `impl World` in `engine-world/src` (not `*_tests.rs`), plus
  `engine-schema`'s `convex.rs` and `convex_api.rs` for the shared types (`Filter`,
  `ConvexHull`);
- the structs and enums those signatures name, through their serde attributes and doc
  comments;
- `engine-ffi/include/rubble.h` (cbindgen's header), for the C++ wrapper;
- the public methods of `WebWorld` written by hand in `engine-world-wasm/src`.

Nothing is compiled: the sources are parsed as text.

## What it writes

All checked in, each starting with a "Generated, do not edit" line.

| File | What |
|---|---|
| `engine-world-wasm/src/generated/world_api.rs` | the `#[wasm_bindgen]` methods of `WebWorld` |
| `engine-webgpu/types/rubble-world.d.ts` | TypeScript types and the `WorldApi` interface |
| `engine-ffi/include/rubble.hpp` | the C++ wrapper `rb::World` over the C ABI |
| `docs/api-reference.md` | each operation's name in every language, and why a method is unbound |

## Commands

From `engine/`:

```sh
cargo test -p engine-api-gen           # fails, naming each file that is stale
BLESS=1 cargo test -p engine-api-gen   # rewrites them
```

The unit tests in `src/` check the name rule and the C header reader.

## Binding a method or a type

- **A method** is bound as soon as every type in its signature can cross, so adding one is
  writing the `pub fn` on `World` and blessing. If it cannot cross it is listed as unbound
  with the first reason. To keep a method out on purpose, add it to `RUST_ONLY` in
  `src/repo.rs` with its reason (a name or a `*` pattern; a pattern that matches nothing
  fails the run).
- **A type** is bound by giving it the serde derives and attributes below, and doc
  comments, which become the TypeScript comments. `EXTRA_TYPES` (types a hand-written
  binding returns) and `EXPORTED_AS` (a type public under another name) are also in
  `src/repo.rs`.
- **Hand-written wins.** A `WebWorld` method with the same JS name written by hand is left
  out of the generated glue. To move a method to the generated API, delete the hand-written
  one and bless.
- **C and C++.** The C ABI is not generated: `engine-ffi` is written by hand because it
  converts axes and units per field (`engine-ffi/src/coords.rs`). Write the C function,
  regenerate `rubble.h` (cbindgen), then bless to get the C++ method. The C name of a Rust
  method follows `src/names.rs` (`body_set_transform` is `rbBody_SetTransform`).
  `tests/c_parity.rs` checks that every bound method has that C function in `rubble.h`,
  or is listed in `C_MISSING` (no C function yet) or, with another name, in `C_RENAMED`
  (both in `src/repo.rs`); both lists must stay exact, so a stale entry fails too.

## Checks on a type

A type crosses only if every one of these holds, and the error names the type:

- it derives `Deserialize` to be given to the World and `Serialize` to be returned by it,
  and every type under it does too;
- `#[serde(rename_all = "camelCase")]` (fields and variants have one name in every
  language; `#[serde(rename = "type")]` on a field is read);
- `#[serde(deny_unknown_fields)]` on an input (unit-only enums are exempt): an unknown
  field is an error, never ignored;
- an enum with data is `#[serde(tag = "type", rename_all_fields = "camelCase")]`;
- structs have named fields, and enum variants are unit, struct or one-field newtypes (no
  tuple variants);
- a recursive type is read once.

A method with a `&mut` parameter, a generic or `async` method, a `#[cfg]` method, a
parameter that is a pattern and a type with no mapping (closures, trait objects,
pointers, a type outside the sources) are unbound, with the reason.

## Limits

- The generator reads the Rust as text. Types in other crates are only seen through
  `EXPORTED_AS` and the two `engine-schema` files in `src/repo.rs`.
- Vehicles, destruction, characters, terrain and guidance are not bound yet (`RUST_ONLY`).
  Events, overlap and cast results of a web frame and the world definition are written by
  hand.
