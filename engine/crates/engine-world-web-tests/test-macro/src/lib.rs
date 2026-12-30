//! `#[test]` where there is no test harness: a page.
//!
//! `#[macro_use] extern crate engine_web_test_macro` puts this attribute before the standard
//! one in every module of the crate, so the tests are compiled as they are written. Each is
//! exported as `test:FILE::NAME` (`by-hand:FILE::NAME` when it is `#[ignore]`d), the name it
//! has in `platforms.rs`, whose modules are one file each.

use proc_macro::{Span, TokenStream, TokenTree};

#[proc_macro_attribute]
pub fn test(_: TokenStream, item: TokenStream) -> TokenStream {
    let mut tokens = item.clone().into_iter();
    let (mut name, mut by_hand) = (None, false);
    while let Some(token) = tokens.next() {
        match token {
            TokenTree::Group(attribute) => by_hand |= attribute.stream().to_string().starts_with("ignore"),
            TokenTree::Ident(word) if word.to_string() == "fn" => {
                name = tokens.next().map(|n| n.to_string());
                break;
            }
            _ => {}
        }
    }
    let name = name.expect("#[test] on a function");
    let file = Span::call_site().file();
    let module = std::path::Path::new(&file).file_stem().expect("a source file").to_string_lossy().into_owned();
    let kind = if by_hand { "by-hand" } else { "test" };
    let export = format!("const _: () = {{ #[export_name = \"{kind}:{module}::{name}\"] extern \"C\" fn run() {{ {name}(); }} }};");
    let mut out = item;
    out.extend(export.parse::<TokenStream>().expect("the export"));
    out
}
