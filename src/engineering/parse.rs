//! Read a loop object from JSON.
//!
//! Unknown keys are ignored. A wrong type or an oversized field fails the read.

use serde_json::{Map, Value};

use super::state::{
    ApprovalMode, BlockKind, Brief, ConflictKind, CriterionSpec, Deviation, DeviationClass,
    Evidence, Facts, Fault, Finding, FindingFact, Findings, Growth, Intent, LoopState, Plan,
    Policy, ReadError, Requirement, Spec, Stage, Task, Tier, Worker, WorkerStatus,
};

const MAX_TEXT: usize = 4_096;
const MAX_ID: usize = 128;
const MAX_ITEMS: usize = 64;
const MAX_FINDINGS: usize = 32;

pub(crate) fn parse_loop(obj: &Map<String, Value>) -> Result<LoopState, ReadError> {
    let (findings, finding_rows) = parse_findings(obj)?;
    Ok(LoopState {
        proposed: optional_tier(obj, "proposed")?.unwrap_or(Tier::Light),
        tier: optional_tier(obj, "tier")?,
        facts: parse_facts(obj)?,
        user_tier: optional_tier(obj, "user_tier")?,
        policy: parse_policy(obj)?,
        stage: optional_stage(obj)?,
        intent: parse_intent(obj)?,
        clarify_blocked: flag(obj, "clarify_blocked", false)?,
        unfamiliar: flag(obj, "unfamiliar", false)?,
        explore_requested: flag(obj, "explore_requested", false)?,
        clarify_stalled: flag(obj, "clarify_stalled", false)?,
        findings,
        finding_rows,
        brief: parse_brief(obj)?,
        spec: parse_spec(obj)?,
        required_spec_generation: number(obj, "required_spec_generation", 0)?,
        plan: parse_plan(obj)?,
        critic_seen: number(obj, "critic_seen", 0)?,
        critic_faults: parse_faults(obj)?,
        spec_approved: flag(obj, "spec_approved", false)?,
        plan_approved: flag(obj, "plan_approved", false)?,
        spec_approved_separate: flag(obj, "spec_approved_separate", false)?,
        approved_commit: optional_text(obj, "approved_commit")?,
        head: optional_text(obj, "head")?,
        workers: parse_workers(obj)?,
        deviations: parse_deviations(obj)?,
        open_questions: flag(obj, "open_questions", false)?,
        reviewer_ran: flag(obj, "reviewer_ran", false)?,
        reviewer_blocking: flag(obj, "reviewer_blocking", false)?,
        in_scope: flag(obj, "in_scope", true)?,
        irreversible_happened: flag(obj, "irreversible_happened", false)?,
        tests_passed: flag(obj, "tests_passed", false)?,
        spec_checked: flag(obj, "spec_checked", false)?,
        criteria: parse_criteria(obj)?,
        user_accepted: flag(obj, "user_accepted", false)?,
        verification_failed: flag(obj, "verification_failed", false)?,
        resubmitted: flag(obj, "resubmitted", false)?,
        growth: parse_growth(obj)?,
    })
}

fn parse_findings(obj: &Map<String, Value>) -> Result<(Findings, Vec<Finding>), ReadError> {
    match obj.get("findings") {
        None | Some(Value::Null) => Ok((Findings::Absent, Vec::new())),
        Some(Value::Array(rows)) => {
            if rows.len() > MAX_FINDINGS {
                return Err(ReadError::Findings);
            }
            let mut findings = Vec::with_capacity(rows.len());
            for row in rows {
                findings.push(parse_finding(row)?);
            }
            Ok((Findings::Present, findings))
        }
        Some(_) => Err(ReadError::Type),
    }
}

fn parse_finding(value: &Value) -> Result<Finding, ReadError> {
    let Some(obj) = value.as_object() else {
        return Err(ReadError::Type);
    };
    Ok(Finding {
        angle: text(obj, "angle", "")?,
        facts: parse_finding_facts(obj)?,
        options: string_list(obj, "options")?,
        risks: string_list(obj, "risks")?,
        questions: string_list(obj, "questions")?,
    })
}

fn parse_finding_facts(obj: &Map<String, Value>) -> Result<Vec<FindingFact>, ReadError> {
    let Some(value) = obj.get("facts") else {
        return Ok(Vec::new());
    };
    let Some(rows) = value.as_array() else {
        return Err(ReadError::Type);
    };
    if rows.len() > MAX_ITEMS {
        return Err(ReadError::Cap);
    }
    let mut facts = Vec::new();
    for row in rows {
        let Some(fact) = row.as_object() else {
            return Err(ReadError::Type);
        };
        facts.push(FindingFact {
            evidence: text(fact, "evidence", "")?,
        });
    }
    Ok(facts)
}

fn parse_facts(obj: &Map<String, Value>) -> Result<Facts, ReadError> {
    let Some(value) = obj.get("facts") else {
        return Ok(Facts::default());
    };
    if value.is_null() {
        return Ok(Facts::default());
    }
    let Some(facts) = value.as_object() else {
        return Err(ReadError::Type);
    };
    Ok(Facts {
        code_change: flag(facts, "code_change", false)?,
        side_effect: flag(facts, "side_effect", false)?,
        irreversible: flag(facts, "irreversible", false)?,
        multi_requirement: flag(facts, "multi_requirement", false)?,
        multi_system: flag(facts, "multi_system", false)?,
    })
}

fn parse_policy(obj: &Map<String, Value>) -> Result<Policy, ReadError> {
    let Some(value) = obj.get("policy") else {
        return Ok(Policy::default());
    };
    if value.is_null() {
        return Ok(Policy::default());
    }
    let Some(policy) = value.as_object() else {
        return Err(ReadError::Type);
    };
    let parsed = Policy {
        floor: optional_tier(policy, "floor")?,
        retries: number(policy, "retries", 3)?.min(8),
        explorers: number(policy, "explorers", 4)?.clamp(1, 8),
        tokens: number(policy, "tokens", 64_000)?.clamp(1, 1_000_000),
        time_secs: number(policy, "time_secs", 600)?.clamp(1, 3_600),
        auto_accept: flag(policy, "auto_accept", true)?,
        approval: optional_approval(policy)?,
    };
    Ok(parsed)
}

fn parse_intent(obj: &Map<String, Value>) -> Result<Intent, ReadError> {
    let Some(value) = obj.get("intent") else {
        return Ok(Intent::default());
    };
    if value.is_null() {
        return Ok(Intent::default());
    }
    let Some(intent) = value.as_object() else {
        return Err(ReadError::Type);
    };
    Ok(Intent {
        goal: flag(intent, "goal", false)?,
        constraints: flag(intent, "constraints", false)?,
        done: flag(intent, "done", false)?,
        out_of_scope: flag(intent, "out_of_scope", false)?,
    })
}

fn parse_spec(obj: &Map<String, Value>) -> Result<Option<Spec>, ReadError> {
    let Some(value) = obj.get("spec") else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(spec) = value.as_object() else {
        return Err(ReadError::Type);
    };
    let requirements = match spec.get("requirements") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(rows)) => {
            if rows.len() > MAX_ITEMS {
                return Err(ReadError::Cap);
            }
            let mut parsed = Vec::with_capacity(rows.len());
            for row in rows {
                parsed.push(parse_requirement(row)?);
            }
            parsed
        }
        Some(_) => return Err(ReadError::Type),
    };
    Ok(Some(Spec {
        generation: number(spec, "generation", 1)?,
        goal: text(spec, "goal", "")?,
        done: text(spec, "done", "")?,
        requirements,
    }))
}

fn parse_requirement(value: &Value) -> Result<Requirement, ReadError> {
    let Some(obj) = value.as_object() else {
        return Err(ReadError::Type);
    };
    let criteria = match obj.get("criteria") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(rows)) => {
            if rows.len() > MAX_ITEMS {
                return Err(ReadError::Cap);
            }
            let mut parsed = Vec::new();
            for row in rows {
                let Some(criterion) = row.as_object() else {
                    return Err(ReadError::Type);
                };
                parsed.push(CriterionSpec {
                    method: text(criterion, "method", "")?,
                });
            }
            parsed
        }
        Some(_) => return Err(ReadError::Type),
    };
    Ok(Requirement {
        id: id_text(obj, "id")?,
        business: flag(obj, "business", false)?,
        criteria,
    })
}

fn parse_plan(obj: &Map<String, Value>) -> Result<Option<Plan>, ReadError> {
    let Some(value) = obj.get("plan") else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(plan) = value.as_object() else {
        return Err(ReadError::Type);
    };
    let Some(rows) = plan.get("tasks").and_then(Value::as_array) else {
        return Err(ReadError::Type);
    };
    if rows.len() > MAX_ITEMS {
        return Err(ReadError::Cap);
    }
    let mut tasks = Vec::with_capacity(rows.len());
    for row in rows {
        tasks.push(parse_task(row)?);
    }
    Ok(Some(Plan {
        generation: number(plan, "generation", 1)?,
        tasks,
    }))
}

fn parse_task(value: &Value) -> Result<Task, ReadError> {
    let Some(obj) = value.as_object() else {
        return Err(ReadError::Type);
    };
    Ok(Task {
        id: id_text(obj, "id")?,
        requirements: id_list(obj, "requirements")?,
        verification: text(obj, "verification", "")?,
        resources: string_list(obj, "resources")?,
        depends_on: id_list(obj, "depends_on")?,
        parallel: flag(obj, "parallel", false)?,
    })
}

fn parse_workers(obj: &Map<String, Value>) -> Result<Vec<Worker>, ReadError> {
    let Some(value) = obj.get("workers") else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let Some(rows) = value.as_array() else {
        return Err(ReadError::Type);
    };
    if rows.len() > MAX_ITEMS {
        return Err(ReadError::Cap);
    }
    let mut workers = Vec::with_capacity(rows.len());
    for row in rows {
        workers.push(parse_worker(row)?);
    }
    Ok(workers)
}

fn parse_worker(value: &Value) -> Result<Worker, ReadError> {
    let Some(obj) = value.as_object() else {
        return Err(ReadError::Type);
    };
    let status = match obj.get("status").and_then(Value::as_str) {
        Some("running") => WorkerStatus::Running,
        Some("done") => WorkerStatus::Done,
        Some("blocked") => WorkerStatus::Blocked,
        _ => return Err(ReadError::Type),
    };
    let block = match obj.get("block") {
        None | Some(Value::Null) => None,
        Some(Value::String(kind)) => match kind.as_str() {
            "technical" => Some(BlockKind::Technical),
            "needs_user" => Some(BlockKind::NeedsUser),
            _ => return Err(ReadError::Type),
        },
        Some(_) => return Err(ReadError::Type),
    };
    let deviation = match obj.get("deviation") {
        None | Some(Value::Null) => None,
        Some(Value::String(kind)) => Some(parse_deviation_class(kind)?),
        Some(_) => return Err(ReadError::Type),
    };
    let conflict = match obj.get("conflict") {
        None | Some(Value::Null) => None,
        Some(Value::String(kind)) => match kind.as_str() {
            "mechanical" => Some(ConflictKind::Mechanical),
            "decision" => Some(ConflictKind::Decision),
            _ => return Err(ReadError::Type),
        },
        Some(_) => return Err(ReadError::Type),
    };
    Ok(Worker {
        id: id_text(obj, "id")?,
        status,
        block,
        attempts: number(obj, "attempts", 0)?,
        deviation,
        conflict,
        resolved: flag(obj, "resolved", false)?,
        options: string_list(obj, "options")?,
        recommendation: text(obj, "recommendation", "")?,
    })
}

fn parse_deviations(obj: &Map<String, Value>) -> Result<Vec<Deviation>, ReadError> {
    let Some(value) = obj.get("deviations") else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let Some(rows) = value.as_array() else {
        return Err(ReadError::Type);
    };
    if rows.len() > MAX_ITEMS {
        return Err(ReadError::Cap);
    }
    let mut deviations = Vec::new();
    for row in rows {
        let Some(item) = row.as_object() else {
            return Err(ReadError::Type);
        };
        let Some(class) = item.get("class").and_then(Value::as_str) else {
            return Err(ReadError::Type);
        };
        deviations.push(Deviation {
            class: parse_deviation_class(class)?,
            worker: text(item, "worker", "")?,
        });
    }
    Ok(deviations)
}

fn parse_deviation_class(value: &str) -> Result<DeviationClass, ReadError> {
    match value {
        "detail" => Ok(DeviationClass::Detail),
        "deferred" => Ok(DeviationClass::Deferred),
        "blocking" => Ok(DeviationClass::Blocking),
        _ => Err(ReadError::Type),
    }
}

fn parse_criteria(obj: &Map<String, Value>) -> Result<Vec<Evidence>, ReadError> {
    let Some(value) = obj.get("criteria") else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let Some(rows) = value.as_array() else {
        return Err(ReadError::Type);
    };
    if rows.len() > MAX_ITEMS {
        return Err(ReadError::Cap);
    }
    let mut criteria = Vec::new();
    for row in rows {
        let Some(item) = row.as_object() else {
            return Err(ReadError::Type);
        };
        criteria.push(Evidence {
            id: id_text(item, "id")?,
            method: text(item, "method", "")?,
            passing: flag(item, "passing", false)?,
            reference: text(item, "reference", "")?,
        });
    }
    Ok(criteria)
}

fn parse_faults(obj: &Map<String, Value>) -> Result<Vec<Fault>, ReadError> {
    let Some(value) = obj.get("critic_faults") else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let Some(rows) = value.as_array() else {
        return Err(ReadError::Type);
    };
    if rows.len() > MAX_ITEMS {
        return Err(ReadError::Cap);
    }
    let mut faults = Vec::new();
    for row in rows {
        let Some(item) = row.as_object() else {
            return Err(ReadError::Type);
        };
        faults.push(Fault {
            code: text(item, "code", "")?,
            task: text(item, "task", "")?,
            requirement: text(item, "requirement", "")?,
            resource: text(item, "resource", "")?,
        });
    }
    Ok(faults)
}

fn parse_brief(obj: &Map<String, Value>) -> Result<Option<Brief>, ReadError> {
    let Some(value) = obj.get("brief") else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(brief) = value.as_object() else {
        return Err(ReadError::Type);
    };
    let mut facts = Vec::new();
    if let Some(rows) = brief.get("facts") {
        let Some(rows) = rows.as_array() else {
            return Err(ReadError::Type);
        };
        if rows.len() > MAX_ITEMS {
            return Err(ReadError::Cap);
        }
        for row in rows {
            let Some(fact) = row.as_object() else {
                return Err(ReadError::Type);
            };
            facts.push((text(fact, "angle", "")?, text(fact, "evidence", "")?));
        }
    }
    Ok(Some(Brief {
        facts,
        options: string_list(brief, "options")?,
        risks: string_list(brief, "risks")?,
        questions: string_list(brief, "questions")?,
    }))
}

fn parse_growth(obj: &Map<String, Value>) -> Result<Option<Growth>, ReadError> {
    match obj.get("growth") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => match value.as_str() {
            "requirements" => Ok(Some(Growth::Requirements)),
            "plan_size" => Ok(Some(Growth::PlanSize)),
            "blocking_scope" => Ok(Some(Growth::BlockingScope)),
            _ => Err(ReadError::Type),
        },
        Some(_) => Err(ReadError::Type),
    }
}

fn optional_tier(obj: &Map<String, Value>, key: &str) -> Result<Option<Tier>, ReadError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Tier::parse(value).map(Some).ok_or(ReadError::Type),
        Some(_) => Err(ReadError::Type),
    }
}

fn optional_stage(obj: &Map<String, Value>) -> Result<Option<Stage>, ReadError> {
    match obj.get("stage") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Stage::parse(value).map(Some).ok_or(ReadError::Type),
        Some(_) => Err(ReadError::Type),
    }
}

fn optional_approval(obj: &Map<String, Value>) -> Result<Option<ApprovalMode>, ReadError> {
    match obj.get("approval") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => ApprovalMode::parse(value).map(Some).ok_or(ReadError::Type),
        Some(_) => Err(ReadError::Type),
    }
}

fn flag(obj: &Map<String, Value>, key: &str, default: bool) -> Result<bool, ReadError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(ReadError::Type),
    }
}

fn number(obj: &Map<String, Value>, key: &str, default: u32) -> Result<u32, ReadError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(value)) => value
            .as_u64()
            .and_then(|number| u32::try_from(number).ok())
            .ok_or(ReadError::Type),
        Some(_) => Err(ReadError::Type),
    }
}

fn text(obj: &Map<String, Value>, key: &str, default: &str) -> Result<String, ReadError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default.to_string()),
        Some(Value::String(value)) if value.chars().count() <= MAX_TEXT => Ok(value.clone()),
        Some(Value::String(_)) => Err(ReadError::Cap),
        Some(_) => Err(ReadError::Type),
    }
}

fn optional_text(obj: &Map<String, Value>, key: &str) -> Result<Option<String>, ReadError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) if value.is_empty() => Ok(None),
        Some(Value::String(value)) if value.chars().count() <= MAX_TEXT => Ok(Some(value.clone())),
        Some(Value::String(_)) => Err(ReadError::Cap),
        Some(_) => Err(ReadError::Type),
    }
}

fn id_text(obj: &Map<String, Value>, key: &str) -> Result<String, ReadError> {
    let value = text(obj, key, "")?;
    if value.chars().count() > MAX_ID {
        return Err(ReadError::Cap);
    }
    Ok(value)
}

fn string_list(obj: &Map<String, Value>, key: &str) -> Result<Vec<String>, ReadError> {
    let Some(value) = obj.get(key) else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let Some(rows) = value.as_array() else {
        return Err(ReadError::Type);
    };
    if rows.len() > MAX_ITEMS {
        return Err(ReadError::Cap);
    }
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let Some(text) = row.as_str() else {
            return Err(ReadError::Type);
        };
        if text.chars().count() > MAX_TEXT {
            return Err(ReadError::Cap);
        }
        out.push(text.to_string());
    }
    Ok(out)
}

fn id_list(obj: &Map<String, Value>, key: &str) -> Result<Vec<String>, ReadError> {
    let rows = string_list(obj, key)?;
    if rows.iter().any(|row| row.chars().count() > MAX_ID) {
        return Err(ReadError::Cap);
    }
    Ok(rows)
}
