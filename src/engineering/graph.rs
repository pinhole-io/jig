//! Agent Engineering Loop as a superglue graph.
//!
//! One graph runs every request. The tier changes the gates.
//! Host steps apply the rules. The builder owns the edges.

use serde_json::Value;
use superglue::graph::{Graph, GraphBuilder, GraphError};

use super::policy::{advance, advance_brief, normalize_finding};

const VISITS: u32 = 8;

/// Build the engineering loop.
///
/// The input object must contain `loop`. The output is `outcome`.
/// `detail` is the user payload. `loop.brief` stays with the orchestrator.
pub fn engineering_graph() -> Result<Graph, GraphError> {
    let finding = Graph::builder("finding")
        .call("check", |_client, state| Ok(normalize_finding(state)))
        .output("check")
        .build()?;

    let graph = Graph::builder("engineering")
        .require("loop")
        .call("triage", stage("triage"))
        .call("clarify", stage("clarify"))
        .call("explore", stage("explore"))
        .fanout("normalize", "loop.findings", finding)
        .call("brief", |_client, state| Ok(advance_brief(state)))
        .call("spec", stage("spec"))
        .call("plan", stage("plan"))
        .call("critic", stage("critic"))
        .call("approve", stage("approve"))
        .call("execute", stage("execute"))
        .call("verify", stage("verify"))
        .call("accept", stage("accept"))
        .call("finish", finish_step);
    let graph = write_step(
        graph,
        &[
            "triage", "clarify", "explore", "brief", "spec", "plan", "critic", "approve",
            "execute", "verify", "accept",
        ],
    );
    let graph = graph.write("finish", "outcome");
    let graph = visit(
        graph,
        &[
            "triage",
            "clarify",
            "explore",
            "normalize",
            "brief",
            "spec",
            "plan",
            "critic",
            "approve",
            "execute",
            "verify",
            "accept",
        ],
    );
    let graph = graph.depends("brief", ["normalize"]);
    let graph = route(
        graph,
        "triage",
        &[
            "clarify", "explore", "spec", "plan", "critic", "approve", "execute", "verify",
            "accept", "finish",
        ],
    );
    let graph = route(graph, "clarify", &["explore", "spec", "finish"]);
    let graph = route(
        graph,
        "explore",
        &["normalize", "clarify", "spec", "finish"],
    );
    let graph = route(graph, "brief", &["clarify", "spec", "finish"]);
    let graph = route(graph, "spec", &["plan", "finish"]);
    let graph = route(graph, "plan", &["critic", "approve", "finish"]);
    let graph = route(graph, "critic", &["plan", "approve", "finish"]);
    let graph = route(graph, "approve", &["execute", "finish"]);
    let graph = route(graph, "execute", &["spec", "verify", "finish"]);
    let graph = route(graph, "verify", &["execute", "accept", "finish"]);
    let graph = route(graph, "accept", &["finish"]);
    graph.output("outcome").build()
}

fn stage(
    name: &'static str,
) -> impl Fn(&superglue::Client, &Value) -> Result<Value, GraphError> + Send + Sync {
    move |_client, state| Ok(advance(name, state))
}

fn finish_step(_client: &superglue::Client, state: &Value) -> Result<Value, GraphError> {
    match state.get("step") {
        Some(step) => Ok(step.clone()),
        None => Ok(advance("missing", state)),
    }
}

fn write_step(mut graph: GraphBuilder, ids: &[&str]) -> GraphBuilder {
    for id in ids {
        graph = graph.write(*id, "step");
    }
    graph
}

fn visit(mut graph: GraphBuilder, ids: &[&str]) -> GraphBuilder {
    for id in ids {
        graph = graph.visits(*id, VISITS);
    }
    graph
}

fn route(mut graph: GraphBuilder, from: &str, targets: &[&str]) -> GraphBuilder {
    for target in targets {
        graph = graph.when(from, "to", Value::String((*target).to_string()), *target);
    }
    graph.otherwise(from, "finish")
}
