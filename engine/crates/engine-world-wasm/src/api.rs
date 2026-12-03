//! What the generated World methods (`generated/world_api.rs`, written by engine-api-gen
//! from the Rust `World`) use to cross to JavaScript: handles as numbers, vectors as
//! number arrays, data types as plain objects read strictly, and errors with a `code`.

use wasm_bindgen::prelude::*;

/// An `Error` whose `code` says what kind it is: `'unsupported'` (the World does not do
/// this yet), `'staleHandle'` (a null, removed or reused handle), `'invalid'` (an argument
/// did not read as its type) or `'error'`.
fn coded(code: &str, message: String) -> JsValue {
    let e = js_sys::Error::new(&message);
    let _ = js_sys::Reflect::set(&e, &"code".into(), &code.into());
    e.into()
}

/// The World's result, its error as a coded `Error` (with the device's own error after
/// it, as `crate::res` adds).
pub fn res<T>(r: anyhow::Result<T>) -> Result<T, JsValue> {
    r.map_err(|e| {
        let code = if e.downcast_ref::<rubble::Unsupported>().is_some() {
            "unsupported"
        } else if e.downcast_ref::<rubble::StaleHandle>().is_some() {
            "staleHandle"
        } else {
            "error"
        };
        let gpu = crate::gpu_error();
        let message = if gpu.is_empty() { format!("{e:#}") } else { format!("{e:#} (GPU: {gpu})") };
        coded(code, message)
    })
}

/// A handle's bits from the number JavaScript holds.
pub fn bits(handle: f64) -> u64 {
    handle as u64
}

/// A handle's bits as a number (exact below 2^53: 21 bits of generation).
pub fn handle(bits: u64) -> f64 {
    debug_assert!(bits < (1 << 53));
    bits as f64
}

/// `N` numbers (a `Vec3`, a `Quat`) from a plain or typed array.
pub fn floats<const N: usize>(what: &str, v: &[f32]) -> Result<[f32; N], JsValue> {
    v.try_into()
        .map_err(|_| coded("invalid", format!("{what}: expected {N} numbers, got {}", v.len())))
}

/// `N` numbers as a plain array.
pub fn numbers(v: &[f32]) -> JsValue {
    v.iter().map(|x| JsValue::from(*x)).collect::<js_sys::Array>().into()
}

/// Handles as a plain array of numbers.
pub fn handles(bits: impl Iterator<Item = u64>) -> JsValue {
    bits.map(|b| JsValue::from(handle(b))).collect::<js_sys::Array>().into()
}

/// A data type from a plain object, strictly: an unknown field, a missing required one
/// or a wrong type is an error naming it. (Through `serde_json::Value`, which is what
/// makes `deny_unknown_fields` hold; the direct path ignores it.)
pub fn from_js<T: serde::de::DeserializeOwned>(what: &str, v: JsValue) -> Result<T, JsValue> {
    let v: serde_json::Value = serde_wasm_bindgen::from_value(v)
        .map_err(|e| coded("invalid", format!("{what}: {e}")))?;
    serde_json::from_value(v).map_err(|e| coded("invalid", format!("{what}: {e}")))
}

/// A data type as a plain object (`null` for `None`).
pub fn to_js<T: serde::Serialize + ?Sized>(v: &T) -> Result<JsValue, JsValue> {
    let v = serde_json::to_value(v).map_err(|e| coded("error", e.to_string()))?;
    serde::Serialize::serialize(&v, &serde_wasm_bindgen::Serializer::json_compatible())
        .map_err(|e| coded("error", e.to_string()))
}
