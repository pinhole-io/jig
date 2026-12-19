//! Stage decisions for one engineering-loop run.
//!
//! The model proposes a tier and fills structured fields.
//! These steps apply the floor, the gates, and the critic.

use serde_json::{Value, json};

use super::critic::check_plan;
use super::emit::loop_json;
use super::state::{
    ApprovalMode, BlockKind, Brief, ConflictKind, Deviation, DeviationClass, Findings, Growth,
    LoopState, ReadError, Stage, Tier, WorkerStatus, approval_max, tier_max,
};

const ANGLES: [&str; 4] = ["modules", "tests", "apis", "risks"];

pub(crate) fn advance(stage: &str, value: &Value) -> Value {
    let mut state = match LoopState::read(value) {
        Ok(state) => state,
        Err(ReadError::Findings) => return invalid("findings_cap"),
        Err(ReadError::Cap) => return invalid("field_cap"),
        Err(ReadError::Type) => return invalid("loop_type"),
    };
    match stage {
        "triage" => step_triage(&mut state),
        "clarify" => step_clarify(&mut state),
        "explore" => step_explore(&mut state),
        "spec" => step_spec(&mut state),
        "plan" => step_plan(&mut state),
        "critic" => step_critic(&mut state),
        "approve" => step_approve(&mut state),
        "execute" => step_execute(&mut state),
        "verify" => step_verify(&mut state),
        "accept" => step_accept(&mut state),
        _ => hold(&mut state, "invalid", None, json!({"reason": "stage"})),
    }
}

pub(crate) fn advance_brief(value: &Value) -> Value {
    let mut state = match LoopState::read(value) {
        Ok(state) => state,
        Err(ReadError::Findings) => return invalid("findings_cap"),
        Err(ReadError::Cap) => return invalid("field_cap"),
        Err(ReadError::Type) => return invalid("loop_type"),
    };
    state.brief = Some(merge_brief(value));
    state.explore_requested = false;
    state.unfamiliar = false;
    state.clarify_stalled = false;
    if needs_ask(&state) {
        go(&mut state, "clarify")
    } else {
        go(&mut state, "spec")
    }
}

pub(crate) fn normalize_finding(value: &Value) -> Value {
    let Some(item) = value.get("item").and_then(Value::as_object) else {
        return json!({"ok": false});
    };
    let angle = item.get("angle").and_then(Value::as_str).unwrap_or("");
    if angle.is_empty() {
        return json!({"ok": false});
    }
    json!({
        "ok": true,
        "angle": angle,
        "facts": item.get("facts").cloned().unwrap_or(json!([])),
        "options": item.get("options").cloned().unwrap_or(json!([])),
        "risks": item.get("risks").cloned().unwrap_or(json!([])),
        "questions": item.get("questions").cloned().unwrap_or(json!([])),
    })
}

fn step_triage(state: &mut LoopState) -> Value {
    match state.growth {
        Some(Growth::Requirements | Growth::PlanSize | Growth::BlockingScope) | None => {}
    }
    state.growth = None;
    let assigned = assign(state);
    let previous = state.tier;
    let next = match previous {
        Some(current) => tier_max(current, assigned),
        None => assigned,
    };
    let rose = match previous {
        Some(current) => next == Tier::Rigorous && current != Tier::Rigorous,
        None => false,
    };
    state.tier = Some(next);
    if rose && !state.spec_approved_separate {
        state.spec_approved = false;
    }
    if head_moved(state) {
        return go(state, "critic");
    }
    if rose && !state.spec_approved_separate && needs_spec_gate(state.stage) {
        return go(state, "approve");
    }
    match state.stage {
        Some(stage) => go(state, stage.as_str()),
        None => go(state, "clarify"),
    }
}

fn step_clarify(state: &mut LoopState) -> Value {
    if needs_ask(state) && should_explore(state) {
        return go(state, "explore");
    }
    if needs_ask(state) {
        let gaps = gaps(state);
        return hold(state, "ask", None, json!({"gaps": gaps}));
    }
    if should_explore(state) {
        return go(state, "explore");
    }
    go(state, "spec")
}

fn step_explore(state: &mut LoopState) -> Value {
    if state.brief.is_some() || !should_explore(state) {
        return after_explore(state);
    }
    if state.findings == Findings::Present {
        return go(state, "normalize");
    }
    let count = state.policy.explorers as usize;
    let angles: Vec<&str> = ANGLES.iter().copied().take(count.max(1)).collect();
    hold(
        state,
        "explore",
        None,
        json!({
            "angles": angles,
            "count": angles.len(),
            "tokens": state.policy.tokens,
            "time_secs": state.policy.time_secs,
        }),
    )
}

fn after_explore(state: &mut LoopState) -> Value {
    if needs_ask(state) {
        go(state, "clarify")
    } else {
        go(state, "spec")
    }
}

fn step_spec(state: &mut LoopState) -> Value {
    let ready = state.spec.as_ref().is_some_and(|spec| {
        spec.generation >= state.required_spec_generation
            && super::critic::spec_ready(state.tier(), spec)
    });
    if ready {
        return go(state, "plan");
    }
    let action = if state.required_spec_generation > 0 {
        "revise_spec"
    } else {
        "draft_spec"
    };
    hold(
        state,
        action,
        None,
        json!({"depth": spec_depth(state.tier())}),
    )
}

fn step_plan(state: &mut LoopState) -> Value {
    let Some(plan) = state.plan.as_ref() else {
        return hold(state, "draft_plan", None, json!({}));
    };
    if plan.generation > state.critic_seen {
        return go(state, "critic");
    }
    if state.critic_faults.is_empty() {
        return go(state, "approve");
    }
    let faults = faults_json(state);
    hold(state, "revise_plan", None, json!({"faults": faults}))
}

fn step_critic(state: &mut LoopState) -> Value {
    let Some(spec) = state.spec.clone() else {
        return hold(
            state,
            "draft_spec",
            None,
            json!({"depth": spec_depth(state.tier())}),
        );
    };
    let Some(plan) = state.plan.clone() else {
        return hold(state, "draft_plan", None, json!({}));
    };
    let faults = check_plan(&spec, &plan);
    state.critic_seen = plan.generation;
    state.critic_faults = faults;
    if state.critic_faults.is_empty() {
        go(state, "approve")
    } else {
        go(state, "plan")
    }
}

fn step_approve(state: &mut LoopState) -> Value {
    match approval_mode(state) {
        ApprovalMode::Auto => {
            state.spec_approved = true;
            state.plan_approved = true;
            go(state, "execute")
        }
        ApprovalMode::Combined if state.spec_approved && state.plan_approved => {
            go(state, "execute")
        }
        ApprovalMode::Combined => hold(state, "approve", Some("spec_plan"), json!({})),
        ApprovalMode::Separate if !state.spec_approved => {
            hold(state, "approve", Some("spec"), json!({}))
        }
        ApprovalMode::Separate if !state.plan_approved => {
            state.spec_approved_separate = true;
            hold(state, "approve", Some("plan"), json!({}))
        }
        ApprovalMode::Separate => {
            state.spec_approved_separate = true;
            go(state, "execute")
        }
    }
}

fn step_execute(state: &mut LoopState) -> Value {
    if state.verification_failed && !state.resubmitted {
        return hold(state, "rework", None, json!({}));
    }
    if state.resubmitted {
        state.verification_failed = false;
        state.resubmitted = false;
    }
    note_deviations(state);
    if let Some(value) = stop_for_blocking(state) {
        return value;
    }
    if let Some(value) = stop_for_user(state) {
        return value;
    }
    if let Some(value) = stop_for_conflict(state) {
        return value;
    }
    if let Some(value) = stop_for_technical(state) {
        return value;
    }
    // Completion is positive evidence: every worker must explicitly report done.
    if !state.workers.is_empty()
        && state
            .workers
            .iter()
            .all(|worker| worker.status == WorkerStatus::Done)
    {
        return go(state, "verify");
    }
    hold(state, "execute", None, execute_detail(state))
}

fn step_verify(state: &mut LoopState) -> Value {
    if verification_passes(state) {
        state.verification_failed = false;
        return go(state, "accept");
    }
    state.verification_failed = true;
    go(state, "execute")
}

fn step_accept(state: &mut LoopState) -> Value {
    if state.user_accepted || auto_accept(state) {
        return hold(state, "accepted", None, json!({}));
    }
    hold(
        state,
        "accept",
        Some("accept"),
        json!({
            "deferred": has_deferred(state),
            "open_questions": state.open_questions,
            "in_scope": state.in_scope,
            "irreversible": state.irreversible_happened,
            "reviewer_blocking": state.reviewer_blocking,
        }),
    )
}

fn assign(state: &LoopState) -> Tier {
    let mut tier = tier_max(state.proposed, floor(&state.facts));
    if let Some(user) = state.user_tier {
        tier = tier_max(tier, user);
    }
    if let Some(policy) = state.policy.floor {
        tier = tier_max(tier, policy);
    }
    tier
}

fn floor(facts: &super::state::Facts) -> Tier {
    if facts.irreversible || facts.multi_requirement || facts.multi_system {
        return Tier::Rigorous;
    }
    if facts.code_change || facts.side_effect {
        return Tier::Standard;
    }
    Tier::Light
}

fn approval_mode(state: &LoopState) -> ApprovalMode {
    let base = match state.tier() {
        Tier::Light => ApprovalMode::Auto,
        Tier::Standard => ApprovalMode::Combined,
        Tier::Rigorous => ApprovalMode::Separate,
    };
    match state.policy.approval {
        Some(mode) => approval_max(base, mode),
        None => base,
    }
}

fn should_explore(state: &LoopState) -> bool {
    if state.brief.is_some() {
        return false;
    }
    if state.tier() == Tier::Rigorous {
        return true;
    }
    state.explore_requested || state.unfamiliar || state.clarify_stalled
}

fn needs_ask(state: &LoopState) -> bool {
    if state.tier() == Tier::Light && !state.clarify_blocked {
        return false;
    }
    !state.intent.goal
        || !state.intent.constraints
        || !state.intent.done
        || !state.intent.out_of_scope
}

fn gaps(state: &LoopState) -> Vec<&'static str> {
    let mut gaps = Vec::new();
    if !state.intent.goal {
        gaps.push("goal");
    }
    if !state.intent.constraints {
        gaps.push("constraints");
    }
    if !state.intent.done {
        gaps.push("done");
    }
    if !state.intent.out_of_scope {
        gaps.push("out_of_scope");
    }
    gaps
}

fn head_moved(state: &LoopState) -> bool {
    match (&state.approved_commit, &state.head) {
        (Some(approved), Some(head)) => approved != head,
        _ => false,
    }
}

fn needs_spec_gate(stage: Option<Stage>) -> bool {
    matches!(stage, Some(Stage::Execute | Stage::Verify | Stage::Accept))
}

fn spec_depth(tier: Tier) -> &'static str {
    match tier {
        Tier::Light => "goal",
        Tier::Standard => "requirements",
        Tier::Rigorous => "business",
    }
}

fn stop_for_blocking(state: &mut LoopState) -> Option<Value> {
    let blocking = state
        .workers
        .iter()
        .any(|worker| worker.deviation == Some(DeviationClass::Blocking));
    if !blocking {
        return None;
    }
    let generation = state.spec.as_ref().map(|spec| spec.generation).unwrap_or(0);
    state.required_spec_generation = generation.saturating_add(1);
    state.spec_approved = false;
    state.plan_approved = false;
    state.spec_approved_separate = false;
    Some(go(state, "spec"))
}

fn stop_for_user(state: &mut LoopState) -> Option<Value> {
    let workers: Vec<String> = state
        .workers
        .iter()
        .filter(|worker| worker.block == Some(BlockKind::NeedsUser))
        .map(|worker| worker.id.clone())
        .collect();
    if workers.is_empty() {
        return None;
    }
    Some(hold(state, "escalate", None, json!({"workers": workers})))
}

fn stop_for_conflict(state: &mut LoopState) -> Option<Value> {
    let decision = state
        .workers
        .iter()
        .find(|worker| worker.conflict == Some(ConflictKind::Decision) && !worker.resolved)
        .map(|worker| {
            (
                worker.id.clone(),
                worker.options.clone(),
                worker.recommendation.clone(),
            )
        });
    if let Some((id, options, recommendation)) = decision {
        return Some(hold(
            state,
            "decide",
            None,
            json!({
                "worker": id,
                "options": options,
                "recommendation": recommendation,
            }),
        ));
    }
    let mechanical = state
        .workers
        .iter()
        .any(|worker| worker.conflict == Some(ConflictKind::Mechanical) && !worker.resolved);
    if mechanical {
        return Some(hold(state, "resolve", None, json!({})));
    }
    None
}

fn stop_for_technical(state: &mut LoopState) -> Option<Value> {
    let technical = state
        .workers
        .iter()
        .find(|worker| worker.block == Some(BlockKind::Technical))
        .map(|worker| (worker.id.clone(), worker.attempts));
    let (id, attempts) = technical?;
    let budget = state.policy.retries;
    if attempts >= budget {
        return Some(hold(
            state,
            "escalate",
            None,
            json!({"workers": [id], "attempts": attempts}),
        ));
    }
    Some(hold(
        state,
        "retry",
        None,
        json!({
            "workers": [id],
            "attempts": attempts,
            "budget": budget,
        }),
    ))
}

fn note_deviations(state: &mut LoopState) {
    let fresh: Vec<Deviation> = state
        .workers
        .iter()
        .filter_map(|worker| {
            worker.deviation.map(|class| Deviation {
                class,
                worker: worker.id.clone(),
            })
        })
        .filter(|deviation| {
            !state
                .deviations
                .iter()
                .any(|seen| seen.worker == deviation.worker && seen.class == deviation.class)
        })
        .collect();
    state.deviations.extend(fresh);
}

fn verification_passes(state: &LoopState) -> bool {
    if !criteria_pass(state) {
        return false;
    }
    if state.facts.code_change && !state.tests_passed {
        return false;
    }
    if state.tier() != Tier::Light && !state.spec_checked {
        return false;
    }
    if state.tier() == Tier::Rigorous && (!state.reviewer_ran || state.reviewer_blocking) {
        return false;
    }
    true
}

fn criteria_pass(state: &LoopState) -> bool {
    !state.criteria.is_empty()
        && state
            .criteria
            .iter()
            .all(|criterion| criterion.passing && !criterion.reference.trim().is_empty())
}

fn auto_accept(state: &LoopState) -> bool {
    if !state.policy.auto_accept || state.irreversible_happened || has_deferred(state) {
        return false;
    }
    if state.tier() == Tier::Light {
        return true;
    }
    if !criteria_pass(state) || state.open_questions || !state.in_scope {
        return false;
    }
    if state.tier() == Tier::Rigorous && (!state.reviewer_ran || state.reviewer_blocking) {
        return false;
    }
    true
}

fn has_deferred(state: &LoopState) -> bool {
    state
        .deviations
        .iter()
        .any(|deviation| deviation.class == DeviationClass::Deferred)
}

fn execute_detail(state: &LoopState) -> Value {
    json!({
        "shape": match state.tier() {
            Tier::Light => "single",
            Tier::Standard => "worktree",
            Tier::Rigorous => "parallel",
        },
        "tokens": state.policy.tokens,
        "time_secs": state.policy.time_secs,
    })
}

fn merge_brief(value: &Value) -> Brief {
    let mut brief = Brief::default();
    let Some(rows) = value.get("normalize").and_then(Value::as_array) else {
        return brief;
    };
    for row in rows {
        if row.get("ok").and_then(Value::as_bool) != Some(true) {
            continue;
        }
        let angle = row.get("angle").and_then(Value::as_str).unwrap_or("");
        push_facts(&mut brief, angle, row.get("facts"));
        push_strings(&mut brief.options, row.get("options"));
        push_strings(&mut brief.risks, row.get("risks"));
        push_strings(&mut brief.questions, row.get("questions"));
    }
    brief
}

fn push_facts(brief: &mut Brief, angle: &str, value: Option<&Value>) {
    let Some(rows) = value.and_then(Value::as_array) else {
        return;
    };
    for row in rows {
        let Some(evidence) = row.get("evidence").and_then(Value::as_str) else {
            continue;
        };
        if evidence.trim().is_empty() {
            continue;
        }
        brief.facts.push((angle.to_string(), evidence.to_string()));
    }
}

fn push_strings(dest: &mut Vec<String>, value: Option<&Value>) {
    let Some(rows) = value.and_then(Value::as_array) else {
        return;
    };
    for row in rows {
        if let Some(text) = row.as_str().filter(|text| !text.trim().is_empty()) {
            dest.push(text.to_string());
        }
    }
}

fn faults_json(state: &LoopState) -> Vec<Value> {
    state
        .critic_faults
        .iter()
        .map(|fault| {
            json!({
                "code": fault.code,
                "task": fault.task,
                "requirement": fault.requirement,
                "resource": fault.resource,
            })
        })
        .collect()
}

fn go(state: &mut LoopState, to: &str) -> Value {
    if let Some(stage) = Stage::parse(to) {
        state.stage = Some(stage);
    }
    directive(to, "continue", None, json!({}), state)
}

fn hold(state: &mut LoopState, action: &str, gate: Option<&str>, detail: Value) -> Value {
    state.stage = resume_stage(action);
    directive("finish", action, gate, detail, state)
}

fn resume_stage(action: &str) -> Option<Stage> {
    Some(match action {
        "ask" => Stage::Clarify,
        "explore" => Stage::Explore,
        "draft_spec" | "revise_spec" => Stage::Spec,
        "draft_plan" | "revise_plan" => Stage::Plan,
        "approve" => Stage::Approve,
        "execute" | "retry" | "escalate" | "resolve" | "decide" | "rework" => Stage::Execute,
        "verify" => Stage::Verify,
        "accept" | "accepted" => Stage::Accept,
        _ => return None,
    })
}

fn directive(
    to: &str,
    action: &str,
    gate: Option<&str>,
    detail: Value,
    state: &LoopState,
) -> Value {
    json!({
        "to": to,
        "action": action,
        "tier": state.tier().as_str(),
        "gate": gate,
        "detail": detail,
        "loop": loop_json(state),
    })
}

fn invalid(reason: &str) -> Value {
    json!({
        "to": "finish",
        "action": "invalid",
        "tier": "light",
        "gate": null,
        "detail": {"reason": reason},
        "loop": {},
    })
}
