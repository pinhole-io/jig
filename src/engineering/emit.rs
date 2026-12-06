//! Write the loop object the caller saves.

use serde_json::{Value, json};

use super::state::{
    ApprovalMode, BlockKind, Brief, ConflictKind, Deviation, DeviationClass, Evidence, Fault,
    Finding, Findings, Growth, LoopState, Plan, Spec, Stage, Tier, Worker, WorkerStatus,
};

pub(crate) fn loop_json(state: &LoopState) -> Value {
    json!({
        "proposed": state.proposed.as_str(),
        "tier": state.tier.map(Tier::as_str),
        "facts": {
            "code_change": state.facts.code_change,
            "side_effect": state.facts.side_effect,
            "irreversible": state.facts.irreversible,
            "multi_requirement": state.facts.multi_requirement,
            "multi_system": state.facts.multi_system,
        },
        "user_tier": state.user_tier.map(Tier::as_str),
        "policy": {
            "floor": state.policy.floor.map(Tier::as_str),
            "retries": state.policy.retries,
            "explorers": state.policy.explorers,
            "tokens": state.policy.tokens,
            "time_secs": state.policy.time_secs,
            "auto_accept": state.policy.auto_accept,
            "approval": state.policy.approval.map(|mode| match mode {
                ApprovalMode::Auto => "auto",
                ApprovalMode::Combined => "combined",
                ApprovalMode::Separate => "separate",
            }),
        },
        "stage": state.stage.map(Stage::as_str),
        "intent": {
            "goal": state.intent.goal,
            "constraints": state.intent.constraints,
            "done": state.intent.done,
            "out_of_scope": state.intent.out_of_scope,
        },
        "clarify_blocked": state.clarify_blocked,
        "unfamiliar": state.unfamiliar,
        "explore_requested": state.explore_requested,
        "clarify_stalled": state.clarify_stalled,
        "findings": findings_json(state),
        "brief": state.brief.as_ref().map(brief_json),
        "spec": state.spec.as_ref().map(spec_json),
        "required_spec_generation": state.required_spec_generation,
        "plan": state.plan.as_ref().map(plan_json),
        "critic_seen": state.critic_seen,
        "critic_faults": state.critic_faults.iter().map(fault_json).collect::<Vec<_>>(),
        "spec_approved": state.spec_approved,
        "plan_approved": state.plan_approved,
        "spec_approved_separate": state.spec_approved_separate,
        "approved_commit": state.approved_commit,
        "head": state.head,
        "workers": state.workers.iter().map(worker_json).collect::<Vec<_>>(),
        "deviations": state.deviations.iter().map(deviation_json).collect::<Vec<_>>(),
        "open_questions": state.open_questions,
        "reviewer_ran": state.reviewer_ran,
        "reviewer_blocking": state.reviewer_blocking,
        "in_scope": state.in_scope,
        "irreversible_happened": state.irreversible_happened,
        "tests_passed": state.tests_passed,
        "spec_checked": state.spec_checked,
        "criteria": state.criteria.iter().map(criterion_json).collect::<Vec<_>>(),
        "user_accepted": state.user_accepted,
        "verification_failed": state.verification_failed,
        "resubmitted": state.resubmitted,
        "growth": state.growth.map(|growth| match growth {
            Growth::Requirements => "requirements",
            Growth::PlanSize => "plan_size",
            Growth::BlockingScope => "blocking_scope",
        }),
    })
}

fn findings_json(state: &LoopState) -> Value {
    if state.findings == Findings::Absent {
        return Value::Null;
    }
    Value::Array(state.finding_rows.iter().map(finding_json).collect())
}

fn finding_json(finding: &Finding) -> Value {
    json!({
        "angle": finding.angle,
        "facts": finding.facts.iter().map(|fact| json!({"evidence": fact.evidence})).collect::<Vec<_>>(),
        "options": finding.options,
        "risks": finding.risks,
        "questions": finding.questions,
    })
}

fn brief_json(brief: &Brief) -> Value {
    json!({
        "facts": brief.facts.iter().map(|(angle, evidence)| json!({"angle": angle, "evidence": evidence})).collect::<Vec<_>>(),
        "options": brief.options,
        "risks": brief.risks,
        "questions": brief.questions,
    })
}

fn spec_json(spec: &Spec) -> Value {
    json!({
        "generation": spec.generation,
        "goal": spec.goal,
        "done": spec.done,
        "requirements": spec.requirements.iter().map(|requirement| json!({
            "id": requirement.id,
            "business": requirement.business,
            "criteria": requirement.criteria.iter().map(|criterion| json!({"method": criterion.method})).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
    })
}

fn plan_json(plan: &Plan) -> Value {
    json!({
        "generation": plan.generation,
        "tasks": plan.tasks.iter().map(|task| json!({
            "id": task.id,
            "requirements": task.requirements,
            "verification": task.verification,
            "resources": task.resources,
            "depends_on": task.depends_on,
            "parallel": task.parallel,
        })).collect::<Vec<_>>(),
    })
}

fn fault_json(fault: &Fault) -> Value {
    json!({
        "code": fault.code,
        "task": fault.task,
        "requirement": fault.requirement,
        "resource": fault.resource,
    })
}

fn worker_json(worker: &Worker) -> Value {
    json!({
        "id": worker.id,
        "status": match worker.status {
            WorkerStatus::Running => "running",
            WorkerStatus::Done => "done",
            WorkerStatus::Blocked => "blocked",
        },
        "block": worker.block.map(|kind| match kind {
            BlockKind::Technical => "technical",
            BlockKind::NeedsUser => "needs_user",
        }),
        "attempts": worker.attempts,
        "deviation": worker.deviation.map(DeviationClass::as_str),
        "conflict": worker.conflict.map(|kind| match kind {
            ConflictKind::Mechanical => "mechanical",
            ConflictKind::Decision => "decision",
        }),
        "resolved": worker.resolved,
        "options": worker.options,
        "recommendation": worker.recommendation,
    })
}

fn deviation_json(deviation: &Deviation) -> Value {
    json!({
        "class": deviation.class.as_str(),
        "worker": deviation.worker,
    })
}

fn criterion_json(criterion: &Evidence) -> Value {
    json!({
        "id": criterion.id,
        "method": criterion.method,
        "passing": criterion.passing,
        "reference": criterion.reference,
    })
}
