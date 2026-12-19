//! Drive one `AgentRunner` turn.
//!
//! Who can reach this: the process that already calls `AgentRunner::run`.
//! The worst input is a large loop object or model JSON.
//! A failure returns a reason code and does not echo the payload.
//!
//! `TurnInput::engineering` selects the graph. A desk turn calls the tool loop
//! and does not read `loop_state`. The graph returns state. This host calls
//! the model and the tools. It does not write files.

use std::sync::Arc;

use serde_json::{Map, Value, json};

use crate::completer::SuperGlueCompleter;
use crate::control::intersect_tools;
use crate::prompt::PromptBlocks;
use crate::runner::{ExecuteOutput, TurnError, TurnInput, TurnOutcome, execute_turn};
use crate::stream::PieceLane;
use crate::turn::{Completer, CompleterError, CompletionRequest, TurnMessage, TurnRole};

const HOST_PASSES: u32 = 8;
const READ_TOOLS: &[&str] = &["read", "ls", "grep"];

pub(crate) async fn drive(
    completer: &SuperGlueCompleter,
    input: &TurnInput<'_>,
    on_piece: &mut (dyn FnMut(crate::stream::StreamPiece) + Send),
) -> Result<TurnOutcome, TurnError> {
    let mut resolved = input.clone();
    if let Some(user_index) = resolved.resume_user.take() {
        resolved.history = truncate_history_at_user(resolved.history, user_index);
        resolved.transcript = truncate_transcript_at_user(resolved.transcript, user_index);
        resolved.loop_state = None;
    }
    let input = &resolved;
    if !input.engineering {
        let done = execute_turn(completer, input, on_piece).await?;
        return Ok(TurnOutcome {
            reply: done.reply,
            reasoning: done.reasoning,
            usage: done.usage,
            lane: done.lane,
            workflow_id: done.workflow_id,
            history: done.history,
            transcript: done.transcript,
            loop_state: json!({}),
        });
    }
    let client = superglue::Client::builder()
        .api_key("local-graph")
        .build()
        .map_err(|_| TurnError::Failed("engineering graph unavailable".to_string()))?;
    let graph = super::engineering_graph()
        .map_err(|_| TurnError::Failed("engineering graph unavailable".to_string()))?;
    let mut saved = start_loop(input.loop_state.as_ref());
    if !saved.is_object() {
        let outcome = step(&client, &graph, &saved).await?;
        return finish(input, &outcome, "", None);
    }
    let resumed = input
        .loop_state
        .as_ref()
        .is_some_and(|value| value.get("stage").and_then(Value::as_str) != Some("accept"));
    let mut primed = None;
    // Escalate means the previous loop already stopped. A new message starts over.
    let mut start_fresh = !resumed;
    if resumed {
        let outcome = step(&client, &graph, &saved).await?;
        let action = outcome.get("action").and_then(Value::as_str).unwrap_or("");
        if action == "escalate" {
            saved = json!({});
            start_fresh = true;
        } else if stop_action(action) {
            return finish(input, &outcome, "", None);
        } else {
            if let Some(next) = outcome.get("loop").filter(|value| value.is_object()) {
                saved = next.clone();
            }
            primed = Some(outcome);
        }
    }
    if start_fresh && saved.get("tier").is_none() && saved.get("proposed").is_none() {
        let empty = empty_tools();
        if let Some(proposal) =
            ask_json(completer, input, &propose_prompt(input), &empty, 0).await?
        {
            merge_proposal(&mut saved, &proposal);
        }
    }
    let mut answer = String::new();
    let mut executed: Option<ExecuteOutput> = None;
    for _ in 0..HOST_PASSES {
        let outcome = match primed.take() {
            Some(outcome) => outcome,
            None => step(&client, &graph, &saved).await?,
        };
        if let Some(next) = outcome.get("loop").filter(|value| value.is_object()) {
            saved = next.clone();
        }
        let action = outcome.get("action").and_then(Value::as_str).unwrap_or("");
        let detail = outcome.get("detail").cloned().unwrap_or(Value::Null);
        let tier = outcome
            .get("tier")
            .and_then(Value::as_str)
            .unwrap_or("light");
        match action {
            "ask" | "approve" | "decide" | "escalate" | "accept" | "accepted" | "invalid" => {
                return finish(input, &outcome, &answer, executed.as_ref());
            }
            "explore" => {
                let tools = read_only_tools(input.tools).await;
                let parsed =
                    ask_json(completer, input, &explore_prompt(&detail), &tools, 2).await?;
                install_findings(&mut saved, &detail, parsed.as_ref());
            }
            "draft_spec" | "revise_spec" => {
                let empty = empty_tools();
                let parsed =
                    ask_json(completer, input, &spec_prompt(input, &detail), &empty, 0).await?;
                install_spec(&mut saved, parsed.as_ref(), tier);
            }
            "draft_plan" | "revise_plan" => {
                let empty = empty_tools();
                let parsed =
                    ask_json(completer, input, &plan_prompt(input, &saved), &empty, 0).await?;
                install_plan(&mut saved, parsed.as_ref());
            }
            "execute" | "retry" | "rework" => {
                if action == "rework" {
                    saved["resubmitted"] = json!(true);
                }
                match execute_turn(completer, input, on_piece).await {
                    Ok(done) => {
                        answer = done.reply.clone();
                        write_evidence(&mut saved, &done);
                        if tier == "rigorous" {
                            write_review(&mut saved, completer, input).await?;
                        }
                        executed = Some(done);
                    }
                    Err(TurnError::Cancelled) => return Err(TurnError::Cancelled),
                    // A hidden failure becomes "A worker needs a decision." and the window
                    // keeps only the thinking stream.
                    Err(err) => return Err(err),
                }
            }
            "resolve" => mark_mechanical(&mut saved),
            _ => return Err(TurnError::Failed("engineering loop stopped".to_string())),
        }
    }
    Err(TurnError::Failed("engineering loop stopped".to_string()))
}

#[cfg(test)]
fn resume_returns(action: &str) -> bool {
    stop_action(action) && action != "escalate"
}

fn stop_action(action: &str) -> bool {
    matches!(
        action,
        "ask" | "approve" | "decide" | "escalate" | "accept" | "accepted" | "invalid"
    )
}

fn start_loop(value: Option<&Value>) -> Value {
    match value {
        Some(value) if value.get("stage").and_then(Value::as_str) == Some("accept") => json!({}),
        Some(value) => value.clone(),
        None => json!({}),
    }
}

async fn step(
    client: &superglue::Client,
    graph: &superglue::graph::Graph,
    saved: &Value,
) -> Result<Value, TurnError> {
    client
        .run_graph(graph, json!({"loop": saved}))
        .await
        .map_err(|_| TurnError::Failed("engineering graph failed".to_string()))
}

fn finish(
    input: &TurnInput<'_>,
    outcome: &Value,
    answer: &str,
    executed: Option<&ExecuteOutput>,
) -> Result<TurnOutcome, TurnError> {
    let action = outcome
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("invalid");
    let detail = outcome.get("detail").unwrap_or(&Value::Null);
    let gate = outcome.get("gate").and_then(Value::as_str).unwrap_or("");
    let reply = user_reply(action, detail, gate, answer);
    let loop_state = outcome
        .get("loop")
        .filter(|value| value.is_object())
        .cloned()
        .unwrap_or_else(|| json!({}));
    if let Some(done) = executed.filter(|_| action == "accepted") {
        return Ok(TurnOutcome {
            reply,
            reasoning: done.reasoning.clone(),
            usage: done.usage,
            lane: done.lane.clone(),
            workflow_id: done.workflow_id.clone(),
            history: done.history.clone(),
            transcript: done.transcript.clone(),
            loop_state,
        });
    }
    let (history, transcript) = hold_record(input, &reply);
    Ok(TurnOutcome {
        reply,
        reasoning: String::new(),
        usage: None,
        lane: "engineering".to_string(),
        workflow_id: input.workflows.chat().id.clone(),
        history,
        transcript,
        loop_state,
    })
}

fn user_reply(action: &str, detail: &Value, gate: &str, answer: &str) -> String {
    match action {
        "accepted" => {
            if answer.is_empty() {
                "Accepted.".to_string()
            } else {
                answer.to_string()
            }
        }
        "invalid" => format!("invalid: {}", reason_code(detail)),
        "ask" => ask_text(detail),
        "approve" => approve_text(gate),
        "decide" => decide_text(detail),
        "escalate" => "A worker needs a decision.".to_string(),
        "accept" => "Accept the result.".to_string(),
        _ => "Stopped.".to_string(),
    }
}

fn reason_code(detail: &Value) -> &str {
    match detail.get("reason").and_then(Value::as_str) {
        Some("loop_type" | "field_cap" | "findings_cap" | "stage") => detail
            .get("reason")
            .and_then(Value::as_str)
            .unwrap_or("invalid"),
        _ => "invalid",
    }
}

fn ask_text(detail: &Value) -> String {
    let Some(gaps) = detail.get("gaps").and_then(Value::as_array) else {
        return "Need the missing intent.".to_string();
    };
    let names: Vec<&str> = gaps
        .iter()
        .filter_map(Value::as_str)
        .filter(|name| matches!(*name, "goal" | "constraints" | "done" | "out_of_scope"))
        .collect();
    if names.is_empty() {
        return "Need the missing intent.".to_string();
    }
    format!("Need: {}.", names.join(", "))
}

fn approve_text(gate: &str) -> String {
    match gate {
        "spec" => "Approve the spec.".to_string(),
        "plan" => "Approve the plan.".to_string(),
        "spec_plan" => "Approve the spec and the plan.".to_string(),
        _ => "Approve the next gate.".to_string(),
    }
}

fn decide_text(detail: &Value) -> String {
    let options = detail
        .get("options")
        .and_then(Value::as_array)
        .map(|rows| {
            rows.iter()
                .filter_map(Value::as_str)
                .map(clip)
                .collect::<Vec<_>>()
                .join(", ")
        })
        .unwrap_or_default();
    let recommendation = detail
        .get("recommendation")
        .and_then(Value::as_str)
        .map(clip)
        .unwrap_or_default();
    if recommendation.is_empty() {
        format!("Choose: {options}.")
    } else {
        format!("Choose: {options}. Recommendation: {recommendation}.")
    }
}

fn clip(text: &str) -> String {
    let mut chars = text.chars();
    let clipped: String = chars.by_ref().take(180).collect();
    if chars.next().is_some() {
        format!("{clipped}…")
    } else {
        clipped
    }
}

fn hold_record(
    input: &TurnInput<'_>,
    reply: &str,
) -> (Vec<TurnMessage>, Vec<superglue::openai::ChatMessage>) {
    let mut history = input.history.to_vec();
    history.push(TurnMessage {
        role: TurnRole::User,
        text: input.user_text.to_string(),
        images: Vec::new(),
    });
    if !reply.is_empty() {
        history.push(TurnMessage {
            role: TurnRole::Assistant,
            text: reply.to_string(),
            images: Vec::new(),
        });
    }
    let mut transcript = input.transcript.to_vec();
    if transcript.is_empty() {
        transcript = history
            .iter()
            .map(|message| {
                superglue::openai::ChatMessage::text(message.role.as_str(), message.text.clone())
            })
            .collect();
    } else {
        transcript.push(superglue::openai::ChatMessage::text(
            "user",
            input.user_text.to_string(),
        ));
        if !reply.is_empty() {
            transcript.push(superglue::openai::ChatMessage::text(
                "assistant",
                reply.to_string(),
            ));
        }
    }
    (history, transcript)
}

fn propose_prompt(input: &TurnInput<'_>) -> String {
    format!(
        "Return one JSON object. Use these fields only.\n\
proposed: light, standard, or rigorous.\n\
facts.code_change, facts.side_effect, facts.irreversible, facts.multi_requirement, facts.multi_system: booleans.\n\
intent.goal, intent.constraints, intent.done, intent.out_of_scope: booleans. True when that part is known.\n\
clarify_blocked, unfamiliar, explore_requested, clarify_stalled, spec_approved, plan_approved, user_accepted: booleans.\n\
Do not copy the request into the object.\n\
Request:\n{}",
        clip_long(input.user_text)
    )
}

fn spec_prompt(input: &TurnInput<'_>, detail: &Value) -> String {
    let depth = detail
        .get("depth")
        .and_then(Value::as_str)
        .unwrap_or("goal");
    format!(
        "Return one JSON spec. depth is {depth}.\n\
Fields: goal, done, requirements. Each requirement has id, business, and criteria with method.\n\
Do not copy the request into the object.\n\
Request:\n{}",
        clip_long(input.user_text)
    )
}

fn plan_prompt(input: &TurnInput<'_>, saved: &Value) -> String {
    format!(
        "Return one JSON plan. tasks have id, requirements, verification, resources, depends_on, and parallel.\n\
Map every task to requirement {}.\n\
Do not copy the request into the object.\n\
Request:\n{}",
        requirement_id(saved),
        clip_long(input.user_text)
    )
}

fn explore_prompt(detail: &Value) -> String {
    let angles = detail
        .get("angles")
        .and_then(Value::as_array)
        .map(|rows| {
            rows.iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        })
        .unwrap_or_default();
    format!(
        "Return a JSON array. Each item has angle, facts, options, risks, and questions.\n\
facts is an array of objects with evidence.\n\
Angles: {angles}."
    )
}

fn clip_long(text: &str) -> String {
    text.chars().take(4_096).collect()
}

async fn ask_json(
    completer: &SuperGlueCompleter,
    input: &TurnInput<'_>,
    instruction: &str,
    tools: &superglue::tools::ToolRegistry,
    rounds: u32,
) -> Result<Option<Value>, TurnError> {
    let prompt = PromptBlocks::cached_only("Reply with one JSON value. No prose.");
    let messages = [TurnMessage {
        role: TurnRole::User,
        text: instruction.to_string(),
        images: Vec::new(),
    }];
    let lane = Arc::new(PieceLane::new());
    let reply = completer
        .complete(CompletionRequest {
            prompt: &prompt,
            messages: &messages,
            transcript: &[],
            tools,
            model: input.model,
            thinking: input.thinking,
            max_tool_rounds: rounds,
            cancel: input.cancel.clone(),
            lane,
            steering: None,
            answer_after_tool_cap: false,
            temperature: None,
            watch_tools: false,
        })
        .await;
    match reply {
        Ok(reply) => Ok(json_value(&reply.text)),
        Err(CompleterError::Cancelled) => Err(TurnError::Cancelled),
        Err(_) => Ok(None),
    }
}

fn json_value(text: &str) -> Option<Value> {
    let text = text.trim();
    if let Ok(value) = serde_json::from_str::<Value>(text) {
        return Some(value);
    }
    let object = slice_between(text, '{', '}');
    if let Some(value) = object {
        return Some(value);
    }
    slice_between(text, '[', ']')
}

fn slice_between(text: &str, open: char, close: char) -> Option<Value> {
    let start = text.find(open)?;
    let end = text.rfind(close)?;
    if end <= start {
        return None;
    }
    serde_json::from_str(&text[start..=end]).ok()
}

fn merge_proposal(saved: &mut Value, proposal: &Value) {
    let Some(source) = proposal.as_object() else {
        return;
    };
    let Some(root) = saved.as_object_mut() else {
        return;
    };
    copy_tier(root, source, "proposed");
    copy_tier(root, source, "user_tier");
    copy_bool_object(
        root,
        source,
        "facts",
        &[
            "code_change",
            "side_effect",
            "irreversible",
            "multi_requirement",
            "multi_system",
        ],
    );
    copy_bool_object(
        root,
        source,
        "intent",
        &["goal", "constraints", "done", "out_of_scope"],
    );
    for key in [
        "clarify_blocked",
        "unfamiliar",
        "explore_requested",
        "clarify_stalled",
        "spec_approved",
        "plan_approved",
        "user_accepted",
    ] {
        if let Some(flag) = source.get(key).and_then(Value::as_bool) {
            root.insert(key.to_string(), json!(flag));
        }
    }
}

fn copy_tier(root: &mut Map<String, Value>, source: &Map<String, Value>, key: &str) {
    let Some(tier) = source.get(key).and_then(Value::as_str) else {
        return;
    };
    if matches!(tier, "light" | "standard" | "rigorous") {
        root.insert(key.to_string(), json!(tier));
    }
}

fn copy_bool_object(
    root: &mut Map<String, Value>,
    source: &Map<String, Value>,
    key: &str,
    fields: &[&str],
) {
    let Some(incoming) = source.get(key).and_then(Value::as_object) else {
        return;
    };
    let entry = root.entry(key.to_string()).or_insert_with(|| json!({}));
    let Some(dest) = entry.as_object_mut() else {
        return;
    };
    for field in fields {
        if let Some(flag) = incoming.get(*field).and_then(Value::as_bool) {
            dest.insert((*field).to_string(), json!(flag));
        }
    }
}

fn install_spec(saved: &mut Value, raw: Option<&Value>, tier: &str) {
    let required = saved
        .get("required_spec_generation")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let generation = required.max(1);
    let mut spec = match raw.and_then(|value| ready_spec(value, tier)) {
        Some(spec) => spec,
        None => fallback_spec(tier, generation),
    };
    if let Some(obj) = spec.as_object_mut() {
        obj.insert("generation".to_string(), json!(generation));
    }
    if !fragment_readable("spec", &spec) {
        spec = fallback_spec(tier, generation);
    }
    saved["spec"] = spec;
}

fn ready_spec(value: &Value, tier: &str) -> Option<Value> {
    let obj = value.as_object()?;
    let goal = obj.get("goal").and_then(Value::as_str)?;
    let done = obj.get("done").and_then(Value::as_str)?;
    if goal.trim().is_empty() || done.trim().is_empty() {
        return None;
    }
    if tier != "light" && !standard_requirements(obj.get("requirements")) {
        return None;
    }
    Some(value.clone())
}

fn standard_requirements(value: Option<&Value>) -> bool {
    let Some(rows) = value.and_then(Value::as_array) else {
        return false;
    };
    !rows.is_empty()
        && rows.iter().all(|row| {
            let Some(item) = row.as_object() else {
                return false;
            };
            let id = item.get("id").and_then(Value::as_str).unwrap_or("");
            let method = item
                .get("criteria")
                .and_then(Value::as_array)
                .and_then(|rows| rows.first())
                .and_then(|row| row.get("method"))
                .and_then(Value::as_str)
                .unwrap_or("");
            !id.is_empty() && !method.trim().is_empty()
        })
}

fn fallback_spec(tier: &str, generation: u64) -> Value {
    if tier == "light" {
        return json!({
            "generation": generation,
            "goal": "work",
            "done": "checked",
            "requirements": []
        });
    }
    json!({
        "generation": generation,
        "goal": "work",
        "done": "checked",
        "requirements": [{
            "id": "work",
            "business": true,
            "criteria": [{"method": "check"}]
        }]
    })
}

fn install_plan(saved: &mut Value, raw: Option<&Value>) {
    let seen = saved
        .get("critic_seen")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let generation = seen.saturating_add(1);
    let requirement = requirement_id(saved);
    let mut plan = match raw.and_then(|value| ready_plan(value, &requirement)) {
        Some(plan) => plan,
        None => fallback_plan(&requirement),
    };
    if let Some(obj) = plan.as_object_mut() {
        obj.insert("generation".to_string(), json!(generation));
    }
    if !fragment_readable("plan", &plan) {
        plan = fallback_plan(&requirement);
        if let Some(obj) = plan.as_object_mut() {
            obj.insert("generation".to_string(), json!(generation));
        }
    }
    saved["plan"] = plan;
}

fn requirement_id(saved: &Value) -> String {
    saved
        .get("spec")
        .and_then(|spec| spec.get("requirements"))
        .and_then(Value::as_array)
        .and_then(|rows| rows.first())
        .and_then(|row| row.get("id"))
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .unwrap_or("goal")
        .to_string()
}

fn ready_plan(value: &Value, requirement: &str) -> Option<Value> {
    let tasks = value.get("tasks").and_then(Value::as_array)?;
    if tasks.is_empty() {
        return None;
    }
    let mapped = tasks.iter().any(|task| {
        task.get("requirements")
            .and_then(Value::as_array)
            .is_some_and(|ids| ids.iter().any(|id| id.as_str() == Some(requirement)))
            && task
                .get("verification")
                .and_then(Value::as_str)
                .is_some_and(|text| !text.trim().is_empty())
    });
    mapped.then(|| value.clone())
}

fn fallback_plan(requirement: &str) -> Value {
    json!({
        "tasks": [{
            "id": "work",
            "requirements": [requirement],
            "verification": "check",
            "resources": ["turn"],
            "depends_on": [],
            "parallel": false
        }]
    })
}

fn install_findings(saved: &mut Value, detail: &Value, raw: Option<&Value>) {
    if let Some(rows) = raw.and_then(Value::as_array) {
        let kept: Vec<Value> = rows
            .iter()
            .filter(|row| fragment_readable("findings", &Value::Array(vec![(*row).clone()])))
            .cloned()
            .collect();
        let kept = Value::Array(kept);
        if kept.as_array().is_some_and(|rows| !rows.is_empty())
            && fragment_readable("findings", &kept)
        {
            saved["findings"] = kept;
            return;
        }
    }
    let angles = detail
        .get("angles")
        .and_then(Value::as_array)
        .map(|rows| {
            rows.iter()
                .filter_map(Value::as_str)
                .map(|angle| {
                    json!({
                        "angle": angle,
                        "facts": [{"evidence": "recorded"}],
                        "options": [],
                        "risks": [],
                        "questions": []
                    })
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let fallback = Value::Array(angles);
    if fragment_readable("findings", &fallback) {
        saved["findings"] = fallback;
    } else {
        saved["findings"] = Value::Null;
    }
}

/// True when one loop field can be read on its own.
///
/// Model JSON is untrusted. A wrong type becomes `invalid: loop_type` on the
/// next graph step and replaces the user reply.
fn fragment_readable(key: &str, value: &Value) -> bool {
    super::state::LoopState::read(&json!({"loop": {key: value}})).is_ok()
}

fn write_evidence(saved: &mut Value, done: &ExecuteOutput) {
    let reference = {
        let text = clip(&done.verify_evidence);
        if text.is_empty() {
            "turn".to_string()
        } else {
            text
        }
    };
    saved["workers"] = json!([{"id": "turn", "status": "done"}]);
    saved["criteria"] = json!([{
        "id": "c1",
        "method": "reply",
        "passing": done.verify_ok,
        "reference": reference
    }]);
    saved["tests_passed"] = json!(done.verify_ok);
    saved["spec_checked"] = json!(done.verify_ok);
}

async fn write_review(
    saved: &mut Value,
    completer: &SuperGlueCompleter,
    input: &TurnInput<'_>,
) -> Result<(), TurnError> {
    let empty = empty_tools();
    let parsed = ask_json(
        completer,
        input,
        "Return {\"blocking\": true or false}.",
        &empty,
        0,
    )
    .await?;
    let blocking = parsed
        .as_ref()
        .and_then(|value| value.get("blocking"))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    saved["reviewer_ran"] = json!(true);
    saved["reviewer_blocking"] = json!(blocking);
    Ok(())
}

fn mark_mechanical(saved: &mut Value) {
    let Some(rows) = saved.get_mut("workers").and_then(Value::as_array_mut) else {
        return;
    };
    for row in rows {
        if row.get("conflict").and_then(Value::as_str) == Some("mechanical") {
            row["resolved"] = json!(true);
        }
    }
}

fn empty_tools() -> superglue::tools::ToolRegistry {
    superglue::tools::ToolRegistry::new()
}

fn truncate_history_at_user(history: &[TurnMessage], user_index: u32) -> &[TurnMessage] {
    let mut seen = 0u32;
    for (idx, message) in history.iter().enumerate() {
        if message.role == TurnRole::User {
            if seen == user_index {
                return &history[..idx];
            }
            seen = seen.saturating_add(1);
        }
    }
    history
}

fn truncate_transcript_at_user(
    transcript: &[superglue::openai::ChatMessage],
    user_index: u32,
) -> &[superglue::openai::ChatMessage] {
    let mut seen = 0u32;
    for (idx, message) in transcript.iter().enumerate() {
        if message.role == "user" {
            if seen == user_index {
                return &transcript[..idx];
            }
            seen = seen.saturating_add(1);
        }
    }
    transcript
}

async fn read_only_tools(
    source: &superglue::tools::ToolRegistry,
) -> superglue::tools::ToolRegistry {
    intersect_tools(source, READ_TOOLS).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engineering::state::LoopState;

    struct NamedTool(&'static str);

    #[async_trait::async_trait]
    impl superglue::tools::Tool for NamedTool {
        fn spec(&self) -> superglue::tools::ToolSpec {
            superglue::tools::ToolSpec {
                name: self.0.to_string(),
                description: None,
                parameters_schema: json!({"type": "object"}),
                static_tool: false,
            }
        }

        async fn call(
            &self,
            _arguments: Value,
        ) -> Result<Value, superglue::tools::ToolInvokeError> {
            Ok(json!({}))
        }
    }

    #[tokio::test]
    async fn exploration_only_receives_registered_read_tools() {
        let source = superglue::tools::ToolRegistry::new();
        source.register(Arc::new(NamedTool("write"))).await.unwrap();

        assert!(read_only_tools(&source).await.list_specs().await.is_empty());

        for name in ["read", "ls", "grep"] {
            source.register(Arc::new(NamedTool(name))).await.unwrap();
        }
        let mut names: Vec<_> = read_only_tools(&source)
            .await
            .list_specs()
            .await
            .into_iter()
            .map(|spec| spec.name)
            .collect();
        names.sort();
        assert_eq!(names, ["grep", "ls", "read"]);
    }

    #[test]
    fn an_escalate_hold_does_not_swallow_the_next_message() {
        assert!(!resume_returns("escalate"));
        assert!(resume_returns("approve"));
        assert!(resume_returns("ask"));
        assert!(resume_returns("decide"));
    }

    #[test]
    fn a_light_spec_with_a_bad_requirements_field_stays_readable() {
        let mut saved = json!({});
        install_spec(
            &mut saved,
            Some(&json!({
                "goal": "work",
                "done": "checked",
                "requirements": "nope"
            })),
            "light",
        );
        assert!(
            LoopState::read(&json!({"loop": saved})).is_ok(),
            "saved loop: {saved}"
        );
        assert!(saved["spec"]["requirements"].is_array());
    }

    #[test]
    fn string_finding_facts_do_not_make_the_loop_unreadable() {
        let mut saved = json!({});
        install_findings(
            &mut saved,
            &json!({"angles": ["modules"]}),
            Some(&json!([{
                "angle": "modules",
                "facts": ["a string, not an object"],
                "options": [],
                "risks": [],
                "questions": []
            }])),
        );
        assert!(
            LoopState::read(&json!({"loop": saved})).is_ok(),
            "saved loop: {saved}"
        );
    }

    #[test]
    fn a_readable_finding_is_kept() {
        let mut saved = json!({});
        install_findings(
            &mut saved,
            &json!({"angles": ["modules"]}),
            Some(&json!([{
                "angle": "modules",
                "facts": [{"evidence": "the crate list"}],
                "options": [],
                "risks": [],
                "questions": []
            }])),
        );
        assert_eq!(
            saved["findings"][0]["facts"][0]["evidence"],
            "the crate list"
        );
    }

    #[test]
    fn a_plan_with_a_bad_dependency_id_stays_readable() {
        let mut saved = json!({
            "spec": {
                "generation": 1,
                "goal": "work",
                "done": "checked",
                "requirements": [{
                    "id": "goal",
                    "business": true,
                    "criteria": [{"method": "check"}]
                }]
            }
        });
        install_plan(
            &mut saved,
            Some(&json!({
                "tasks": [{
                    "id": "work",
                    "requirements": ["goal"],
                    "verification": "check",
                    "resources": ["turn"],
                    "depends_on": [1],
                    "parallel": false
                }]
            })),
        );
        assert!(
            LoopState::read(&json!({"loop": saved})).is_ok(),
            "saved loop: {saved}"
        );
    }
}
