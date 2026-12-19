use serde_json::{Value, json};
use superglue::Client;

use super::engineering_graph;

async fn run(body: Value) -> Result<Value, String> {
    let graph = engineering_graph().map_err(|error| error.to_string())?;
    let client = Client::builder()
        .api_key("test")
        .build()
        .map_err(|error| error.to_string())?;
    client
        .run_graph(&graph, json!({"loop": body}))
        .await
        .map_err(|error| error.to_string())
}

async fn traced(body: Value) -> Result<(Value, String), String> {
    let graph = engineering_graph().map_err(|error| error.to_string())?;
    let client = Client::builder()
        .api_key("test")
        .build()
        .map_err(|error| error.to_string())?;
    let run = client
        .run_graph_traced(&graph, json!({"loop": body}))
        .await
        .map_err(|error| error.to_string())?;
    Ok((run.value().clone(), run.mermaid().to_string()))
}

fn field<'a>(value: &'a Value, key: &str) -> Result<&'a str, String> {
    value
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing {key}"))
}

fn ready_intent() -> Value {
    json!({"goal": true, "constraints": true, "done": true, "out_of_scope": true})
}

fn movie() -> Value {
    json!({
        "proposed": "light",
        "intent": ready_intent(),
        "spec": {
            "goal": "Find a Friday movie",
            "done": "A listing for that title, that venue, and that Friday"
        },
        "plan": {
            "generation": 1,
            "tasks": [{
                "id": "search",
                "requirements": ["goal"],
                "verification": "listing",
                "resources": ["listing"],
                "depends_on": [],
                "parallel": false
            }]
        },
        "criteria": [{
            "id": "c1",
            "method": "listing",
            "passing": true,
            "reference": "listing:title-venue-friday"
        }],
        "workers": [{"id": "w1", "status": "done"}]
    })
}

fn standard_change() -> Value {
    json!({
        "proposed": "light",
        "facts": {"code_change": true},
        "intent": ready_intent(),
        "spec": {
            "goal": "Fix the crash",
            "done": "The test passes",
            "requirements": [{
                "id": "fix",
                "criteria": [{"method": "cargo test"}]
            }]
        },
        "plan": {
            "generation": 1,
            "tasks": [{
                "id": "patch",
                "requirements": ["fix"],
                "verification": "cargo test",
                "resources": ["src/lib.rs"],
                "depends_on": [],
                "parallel": false
            }]
        },
        "spec_approved": true,
        "plan_approved": true,
        "tests_passed": true,
        "spec_checked": true,
        "criteria": [{
            "id": "c1",
            "method": "cargo test",
            "passing": true,
            "reference": "tests::crash_is_gone"
        }],
        "workers": [{"id": "w1", "status": "done"}]
    })
}

#[tokio::test]
async fn request_text_does_not_choose_the_tier() -> Result<(), String> {
    let mut body = json!({
        "proposed": "light",
        "request": "change the code and delete production",
        "intent": ready_intent(),
        "brief": {"facts": [], "options": [], "risks": [], "questions": []}
    });
    body["intent"] = ready_intent();
    let outcome = run(body).await?;
    if field(&outcome, "tier")? != "light" {
        return Err(format!("tier was {}", outcome["tier"]));
    }
    if outcome["loop"].get("request").is_some() {
        return Err("the request text was stored".to_string());
    }
    if field(&outcome, "action")? != "draft_spec" {
        return Err(format!("action was {}", outcome["action"]));
    }
    Ok(())
}

#[tokio::test]
async fn code_change_floors_a_light_proposal() -> Result<(), String> {
    let outcome = run(json!({
        "proposed": "light",
        "facts": {"code_change": true}
    }))
    .await?;
    if field(&outcome, "tier")? != "standard" {
        return Err(format!("tier was {}", outcome["tier"]));
    }
    if field(&outcome, "action")? != "ask" {
        return Err(format!("action was {}", outcome["action"]));
    }
    Ok(())
}

#[tokio::test]
async fn irreversible_and_user_tier_follow_the_floor() -> Result<(), String> {
    let rigorous = run(json!({
        "proposed": "light",
        "facts": {"irreversible": true},
        "intent": ready_intent(),
        "brief": {"facts": [], "options": [], "risks": [], "questions": []}
    }))
    .await?;
    if field(&rigorous, "tier")? != "rigorous" || field(&rigorous, "action")? != "draft_spec" {
        return Err(format!("irreversible produced {rigorous}"));
    }
    if rigorous["detail"]["depth"] != "business" {
        return Err("rigorous spec depth was not business".to_string());
    }

    let raised = run(json!({
        "proposed": "light",
        "user_tier": "rigorous",
        "intent": ready_intent(),
        "brief": {"facts": [], "options": [], "risks": [], "questions": []}
    }))
    .await?;
    if field(&raised, "tier")? != "rigorous" {
        return Err("a user raise did not stick".to_string());
    }

    let held = run(json!({
        "proposed": "rigorous",
        "user_tier": "light",
        "intent": ready_intent(),
        "brief": {"facts": [], "options": [], "risks": [], "questions": []}
    }))
    .await?;
    if field(&held, "tier")? != "rigorous" {
        return Err("a user tier lowered the floor".to_string());
    }
    Ok(())
}

#[tokio::test]
async fn light_movie_search_accepts_with_evidence() -> Result<(), String> {
    let outcome = run(movie()).await?;
    if field(&outcome, "action")? != "accepted" {
        return Err(format!("action was {}", outcome["action"]));
    }
    if field(&outcome, "tier")? != "light" {
        return Err(format!("tier was {}", outcome["tier"]));
    }
    if !outcome["gate"].is_null() {
        return Err("light acceptance asked for a gate".to_string());
    }
    Ok(())
}

#[tokio::test]
async fn light_work_uses_one_agent() -> Result<(), String> {
    let mut body = movie();
    body.as_object_mut().ok_or("movie")?.remove("workers");
    let outcome = run(body).await?;
    if field(&outcome, "action")? != "execute" {
        return Err(format!("action was {}", outcome["action"]));
    }
    if outcome["detail"]["shape"] != "single" {
        return Err(format!("shape was {}", outcome["detail"]["shape"]));
    }
    Ok(())
}

#[tokio::test]
async fn standard_stops_at_the_combined_gate() -> Result<(), String> {
    let mut body = standard_change();
    let object = body.as_object_mut().ok_or("body")?;
    object.remove("spec_approved");
    object.remove("plan_approved");
    let outcome = run(body).await?;
    if field(&outcome, "tier")? != "standard" {
        return Err(format!("tier was {}", outcome["tier"]));
    }
    if field(&outcome, "action")? != "approve" || field(&outcome, "gate")? != "spec_plan" {
        return Err(format!(
            "gate was {} {}",
            outcome["action"], outcome["gate"]
        ));
    }
    Ok(())
}

#[tokio::test]
async fn policy_cannot_loosen_a_standard_gate() -> Result<(), String> {
    let mut body = standard_change();
    let object = body.as_object_mut().ok_or("body")?;
    object.remove("spec_approved");
    object.remove("plan_approved");
    object.insert("policy".to_string(), json!({"approval": "auto"}));
    let outcome = run(body).await?;
    if field(&outcome, "gate")? != "spec_plan" {
        return Err(format!("gate was {}", outcome["gate"]));
    }
    Ok(())
}

#[tokio::test]
async fn rigorous_asks_for_the_spec_before_the_plan() -> Result<(), String> {
    let spec = run(json!({
        "proposed": "rigorous",
        "intent": ready_intent(),
        "brief": {"facts": [], "options": [], "risks": [], "questions": []},
        "spec": {
            "goal": "Ship the export",
            "done": "The three reports match",
            "requirements": [
                {"id": "rows", "business": true, "criteria": [{"method": "fixture"}]},
                {"id": "format", "business": false, "criteria": [{"method": "snapshot"}]}
            ]
        },
        "plan": {
            "generation": 1,
            "tasks": [
                {
                    "id": "rows",
                    "requirements": ["rows"],
                    "verification": "fixture",
                    "resources": ["src/rows.rs"],
                    "depends_on": [],
                    "parallel": true
                },
                {
                    "id": "format",
                    "requirements": ["format"],
                    "verification": "snapshot",
                    "resources": ["src/format.rs"],
                    "depends_on": [],
                    "parallel": true
                }
            ]
        }
    }))
    .await?;
    if field(&spec, "gate")? != "spec" {
        return Err(format!("first gate was {}", spec["gate"]));
    }

    let plan = run(json!({
        "proposed": "rigorous",
        "intent": ready_intent(),
        "brief": {"facts": [], "options": [], "risks": [], "questions": []},
        "spec_approved": true,
        "spec": {
            "goal": "Ship the export",
            "done": "The three reports match",
            "requirements": [
                {"id": "rows", "business": true, "criteria": [{"method": "fixture"}]}
            ]
        },
        "plan": {
            "generation": 1,
            "tasks": [{
                "id": "rows",
                "requirements": ["rows"],
                "verification": "fixture",
                "resources": ["src/rows.rs"],
                "depends_on": [],
                "parallel": false
            }]
        }
    }))
    .await?;
    if field(&plan, "gate")? != "plan" {
        return Err(format!("second gate was {}", plan["gate"]));
    }
    if plan["loop"]["spec_approved_separate"] != true {
        return Err("spec approval was not recorded as separate".to_string());
    }
    Ok(())
}

#[tokio::test]
async fn clarify_explores_then_asks_without_the_brief() -> Result<(), String> {
    let (outcome, diagram) = traced(json!({
        "proposed": "light",
        "facts": {"side_effect": true},
        "intent": {"goal": false, "constraints": true, "done": false, "out_of_scope": true},
        "clarify_stalled": true,
        "findings": [{
            "angle": "apis",
            "facts": [{"evidence": "https://example.test/films"}],
            "options": [],
            "risks": [],
            "questions": ["which city"]
        }]
    }))
    .await?;
    if field(&outcome, "action")? != "ask" {
        return Err(format!("action was {}", outcome["action"]));
    }
    if outcome["detail"]["gaps"] != json!(["goal", "done"]) {
        return Err(format!("gaps were {}", outcome["detail"]["gaps"]));
    }
    let detail = outcome["detail"].to_string();
    if detail.contains("example.test") || detail.contains("which city") {
        return Err("the brief was shown to the user".to_string());
    }
    let brief = outcome["loop"]["brief"].to_string();
    if !brief.contains("example.test") || !brief.contains("which city") {
        return Err("the brief did not keep the finding".to_string());
    }
    if !diagram.contains("clarify · call · ran 2") {
        return Err(diagram);
    }
    if !diagram.contains("normalize · fanout · ran") {
        return Err("explorers did not fan out".to_string());
    }
    Ok(())
}

#[tokio::test]
async fn light_does_not_ask_unless_blocked() -> Result<(), String> {
    let outcome = run(json!({
        "proposed": "light",
        "brief": {"facts": [], "options": [], "risks": [], "questions": []}
    }))
    .await?;
    if field(&outcome, "action")? != "draft_spec" {
        return Err(format!("action was {}", outcome["action"]));
    }
    Ok(())
}

#[tokio::test]
async fn critic_rejects_a_bad_plan() -> Result<(), String> {
    let overlap = run(json!({
        "proposed": "light",
        "intent": ready_intent(),
        "spec": {"goal": "Find a movie", "done": "A Friday listing"},
        "plan": {
            "generation": 1,
            "tasks": [
                {
                    "id": "a",
                    "requirements": ["goal"],
                    "verification": "listing",
                    "resources": ["src/lib.rs"],
                    "depends_on": [],
                    "parallel": true
                },
                {
                    "id": "b",
                    "requirements": ["goal"],
                    "verification": "listing",
                    "resources": ["src/lib.rs"],
                    "depends_on": [],
                    "parallel": true
                }
            ]
        }
    }))
    .await?;
    if field(&overlap, "action")? != "revise_plan" {
        return Err(format!("overlap action was {}", overlap["action"]));
    }
    if overlap["detail"]["faults"][0]["code"] != "parallel_overlap" {
        return Err(format!("faults were {}", overlap["detail"]["faults"]));
    }

    let cycle = run(json!({
        "proposed": "light",
        "intent": ready_intent(),
        "spec": {"goal": "Find a movie", "done": "A Friday listing"},
        "plan": {
            "generation": 1,
            "tasks": [
                {
                    "id": "a",
                    "requirements": ["goal"],
                    "verification": "listing",
                    "resources": ["a"],
                    "depends_on": ["b"],
                    "parallel": false
                },
                {
                    "id": "b",
                    "requirements": ["goal"],
                    "verification": "listing",
                    "resources": ["b"],
                    "depends_on": ["a"],
                    "parallel": false
                }
            ]
        }
    }))
    .await?;
    let codes = cycle["detail"]["faults"].to_string();
    if !codes.contains("dependency_cycle") {
        return Err(format!("cycle faults were {codes}"));
    }

    let orphan = run(json!({
        "proposed": "light",
        "intent": ready_intent(),
        "spec": {"goal": "Find a movie", "done": "A Friday listing"},
        "plan": {
            "generation": 1,
            "tasks": [{
                "id": "extra",
                "requirements": ["other"],
                "verification": "",
                "resources": [],
                "depends_on": ["missing"],
                "parallel": false
            }]
        }
    }))
    .await?;
    let codes = orphan["detail"]["faults"].to_string();
    if !codes.contains("orphan_task")
        || !codes.contains("missing_verification")
        || !codes.contains("unknown_dependency")
        || !codes.contains("unmapped_requirement")
    {
        return Err(format!("orphan faults were {codes}"));
    }
    Ok(())
}

#[tokio::test]
async fn blocking_deviation_returns_to_the_spec() -> Result<(), String> {
    let mut body = standard_change();
    body["workers"] = json!([{
        "id": "w1",
        "status": "done",
        "deviation": "blocking"
    }]);
    let outcome = run(body).await?;
    if field(&outcome, "action")? != "revise_spec" {
        return Err(format!("action was {}", outcome["action"]));
    }
    if outcome["loop"]["spec_approved"] != false || outcome["loop"]["plan_approved"] != false {
        return Err("approvals stayed set".to_string());
    }
    if outcome["loop"]["required_spec_generation"] != 2 {
        return Err(format!(
            "required generation was {}",
            outcome["loop"]["required_spec_generation"]
        ));
    }
    Ok(())
}

#[tokio::test]
async fn reasonless_blocked_workers_do_not_complete_execution() -> Result<(), String> {
    for workers in [
        json!([{"id": "w1", "status": "blocked"}]),
        json!([{"id": "w1", "status": "blocked", "block": null}]),
        json!([
            {"id": "done", "status": "done"},
            {"id": "blocked", "status": "blocked"}
        ]),
        json!([
            {"id": "running", "status": "running"},
            {"id": "blocked", "status": "blocked"}
        ]),
    ] {
        let mut body = standard_change();
        body["workers"] = workers;
        let outcome = run(body).await?;
        if field(&outcome, "action")? != "execute" {
            return Err(format!("incomplete workers produced {outcome}"));
        }
        if outcome["loop"]["stage"] != "execute" {
            return Err(format!("incomplete workers left execution: {outcome}"));
        }
    }
    let mut complete = standard_change();
    complete["workers"] = json!([
        {"id": "w1", "status": "done"},
        {"id": "w2", "status": "done"}
    ]);
    let outcome = run(complete).await?;
    if field(&outcome, "action")? != "accepted" {
        return Err(format!("completed workers produced {outcome}"));
    }
    Ok(())
}

#[tokio::test]
async fn blocks_retry_or_escalate() -> Result<(), String> {
    let mut retry = standard_change();
    retry["workers"] = json!([{
        "id": "w1",
        "status": "blocked",
        "block": "technical",
        "attempts": 1
    }]);
    let outcome = run(retry).await?;
    if field(&outcome, "action")? != "retry" {
        return Err(format!("retry action was {}", outcome["action"]));
    }

    let mut spent = standard_change();
    spent["workers"] = json!([{
        "id": "w1",
        "status": "blocked",
        "block": "technical",
        "attempts": 3
    }]);
    let outcome = run(spent).await?;
    if field(&outcome, "action")? != "escalate" {
        return Err(format!("spent action was {}", outcome["action"]));
    }

    let mut ask = standard_change();
    ask["workers"] = json!([{
        "id": "w1",
        "status": "blocked",
        "block": "needs_user",
        "attempts": 0
    }]);
    let outcome = run(ask).await?;
    if field(&outcome, "action")? != "escalate" {
        return Err(format!("needs-user action was {}", outcome["action"]));
    }
    Ok(())
}

#[tokio::test]
async fn conflicts_split_decision_from_mechanical() -> Result<(), String> {
    let mut decision = standard_change();
    decision["workers"] = json!([{
        "id": "w1",
        "status": "done",
        "conflict": "decision",
        "options": ["rows", "columns"],
        "recommendation": "rows"
    }]);
    let outcome = run(decision).await?;
    if field(&outcome, "action")? != "decide" {
        return Err(format!("decision action was {}", outcome["action"]));
    }
    if outcome["detail"]["recommendation"] != "rows" {
        return Err("the recommendation was dropped".to_string());
    }

    let mut mechanical = standard_change();
    mechanical["workers"] = json!([{
        "id": "w1",
        "status": "done",
        "conflict": "mechanical"
    }]);
    let outcome = run(mechanical).await?;
    if field(&outcome, "action")? != "resolve" {
        return Err(format!("mechanical action was {}", outcome["action"]));
    }
    if !outcome["gate"].is_null() {
        return Err("a mechanical conflict asked the user".to_string());
    }
    Ok(())
}

#[tokio::test]
async fn deferred_and_irreversible_disable_auto_accept() -> Result<(), String> {
    let mut deferred = standard_change();
    deferred["workers"] = json!([{
        "id": "w1",
        "status": "done",
        "deviation": "deferred"
    }]);
    let outcome = run(deferred).await?;
    if field(&outcome, "action")? != "accept" || field(&outcome, "gate")? != "accept" {
        return Err(format!("deferred action was {}", outcome["action"]));
    }
    if outcome["detail"]["deferred"] != true {
        return Err("the deferred flag was hidden".to_string());
    }

    let mut irreversible = movie();
    irreversible["irreversible_happened"] = json!(true);
    let outcome = run(irreversible).await?;
    if field(&outcome, "action")? != "accept" {
        return Err(format!("irreversible action was {}", outcome["action"]));
    }
    Ok(())
}

#[tokio::test]
async fn a_moved_head_reruns_the_critic() -> Result<(), String> {
    let mut moved = movie();
    moved["stage"] = json!("execute");
    moved["approved_commit"] = json!("aaa");
    moved["head"] = json!("bbb");
    let (outcome, diagram) = traced(moved).await?;
    if field(&outcome, "action")? != "accepted" {
        return Err(format!("action was {}", outcome["action"]));
    }
    if !diagram.contains("critic · call · ran") {
        return Err(diagram);
    }

    let mut same = movie();
    same["stage"] = json!("execute");
    same["approved_commit"] = json!("aaa");
    same["head"] = json!("aaa");
    let (_outcome, diagram) = traced(same).await?;
    if !diagram.contains("critic · call · skipped") {
        return Err(diagram);
    }
    Ok(())
}

#[tokio::test]
async fn a_failed_check_sends_the_task_back() -> Result<(), String> {
    let mut body = movie();
    body["criteria"][0]["passing"] = json!(false);
    let outcome = run(body).await?;
    if field(&outcome, "action")? != "rework" {
        return Err(format!("action was {}", outcome["action"]));
    }
    Ok(())
}

#[tokio::test]
async fn retriage_only_moves_up() -> Result<(), String> {
    let held = run(json!({
        "proposed": "light",
        "tier": "standard",
        "growth": "plan_size",
        "intent": ready_intent(),
        "brief": {"facts": [], "options": [], "risks": [], "questions": []}
    }))
    .await?;
    if field(&held, "tier")? != "standard" {
        return Err(format!("tier fell to {}", held["tier"]));
    }

    let rose = run(json!({
        "proposed": "light",
        "tier": "standard",
        "growth": "requirements",
        "facts": {"multi_system": true},
        "intent": ready_intent(),
        "brief": {"facts": [], "options": [], "risks": [], "questions": []}
    }))
    .await?;
    if field(&rose, "tier")? != "rigorous" {
        return Err(format!("tier stayed {}", rose["tier"]));
    }
    let mut running = standard_change();
    running["tier"] = json!("standard");
    running["stage"] = json!("execute");
    running["facts"]["multi_system"] = json!(true);
    let outcome = run(running).await?;
    if field(&outcome, "tier")? != "rigorous" || field(&outcome, "gate")? != "spec" {
        return Err(format!(
            "rise produced {} {}",
            outcome["tier"], outcome["gate"]
        ));
    }
    if outcome["loop"]["spec_approved"] != false {
        return Err("a combined spec approval counted as a separate one".to_string());
    }
    Ok(())
}

#[tokio::test]
async fn a_bad_loop_returns_a_reason_code() -> Result<(), String> {
    let outcome = run(json!("no")).await?;
    if field(&outcome, "action")? != "invalid" || outcome["detail"]["reason"] != "loop_type" {
        return Err(format!("invalid produced {outcome}"));
    }
    Ok(())
}
