//! Spec source to a syntax tree, without resolving any name.

pub mod ast;
mod lexer;
mod parser;
mod token;

pub use parser::parse;
