//! Agent Engineering Loop.
//!
//! Who can reach this: the process that runs the graph.
//! The worst input is a large JSON object. Caps reject it.
//! A failure returns a reason code and does not echo the payload.
//!
//! Artifact storage and non-code worker isolation are not decided.
//! The graph returns state. It does not write files or perform side effects.

mod critic;
mod emit;
mod graph;
pub(crate) mod host;
mod parse;
mod policy;
mod state;

pub use graph::engineering_graph;

#[cfg(test)]
mod tests;
