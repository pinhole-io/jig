//! Mechanical plan check. The user sees a plan only after this passes.

use super::state::{Fault, Plan, Requirement, Spec, Task, Tier};

pub(crate) fn check_plan(spec: &Spec, plan: &Plan) -> Vec<Fault> {
    if plan.tasks.len() > 64 {
        return vec![fault("too_many_tasks", "", "", "")];
    }
    let ids = requirement_ids(spec);
    let mut faults = Vec::new();
    for requirement in &ids {
        let covered = plan
            .tasks
            .iter()
            .any(|task| task.requirements.iter().any(|id| id == requirement));
        if !covered {
            faults.push(fault("unmapped_requirement", "", requirement, ""));
        }
    }
    for task in &plan.tasks {
        if task.requirements.is_empty()
            || task
                .requirements
                .iter()
                .any(|id| !ids.iter().any(|known| known == id))
        {
            faults.push(fault("orphan_task", &task.id, "", ""));
        }
        if task.verification.trim().is_empty() {
            faults.push(fault("missing_verification", &task.id, "", ""));
        }
    }
    faults.extend(parallel_overlaps(plan));
    faults.extend(dependency_faults(plan));
    faults
}

fn requirement_ids(spec: &Spec) -> Vec<String> {
    if spec.requirements.is_empty() && !spec.goal.is_empty() {
        return vec!["goal".to_string()];
    }
    spec.requirements
        .iter()
        .map(|requirement| requirement.id.clone())
        .filter(|id| !id.is_empty())
        .collect()
}

pub(crate) fn spec_ready(tier: Tier, spec: &Spec) -> bool {
    if tier == Tier::Light {
        return !spec.goal.trim().is_empty() && !spec.done.trim().is_empty();
    }
    if !standard_ready(&spec.requirements) {
        return false;
    }
    if tier == Tier::Rigorous {
        return spec
            .requirements
            .iter()
            .any(|requirement| requirement.business);
    }
    true
}

fn standard_ready(requirements: &[Requirement]) -> bool {
    !requirements.is_empty()
        && requirements.iter().all(|requirement| {
            !requirement.id.is_empty()
                && requirement
                    .criteria
                    .iter()
                    .any(|criterion| !criterion.method.trim().is_empty())
        })
}

fn parallel_overlaps(plan: &Plan) -> Vec<Fault> {
    let mut faults = Vec::new();
    let parallel: Vec<&Task> = plan.tasks.iter().filter(|task| task.parallel).collect();
    for (index, left) in parallel.iter().enumerate() {
        for right in parallel.iter().skip(index + 1) {
            for resource in &left.resources {
                if resource.is_empty() {
                    continue;
                }
                if right.resources.iter().any(|other| other == resource) {
                    faults.push(fault("parallel_overlap", &left.id, &right.id, resource));
                }
            }
        }
    }
    faults
}

fn dependency_faults(plan: &Plan) -> Vec<Fault> {
    let mut faults = Vec::new();
    for task in &plan.tasks {
        for dependency in &task.depends_on {
            if !plan.tasks.iter().any(|other| other.id == *dependency) {
                faults.push(fault("unknown_dependency", &task.id, dependency, ""));
            }
        }
    }
    if has_cycle(plan) {
        faults.push(fault("dependency_cycle", "", "", ""));
    }
    faults
}

fn has_cycle(plan: &Plan) -> bool {
    let mut color = vec![0u8; plan.tasks.len()];
    for start in 0..plan.tasks.len() {
        if color[start] == 0 && cycle_from(plan, start, &mut color) {
            return true;
        }
    }
    false
}

fn cycle_from(plan: &Plan, current: usize, color: &mut [u8]) -> bool {
    color[current] = 1;
    for dependency in &plan.tasks[current].depends_on {
        let Some(next) = plan.tasks.iter().position(|task| task.id == *dependency) else {
            continue;
        };
        if color[next] == 1 || (color[next] == 0 && cycle_from(plan, next, color)) {
            return true;
        }
    }
    color[current] = 2;
    false
}

fn fault(code: &str, task: &str, requirement: &str, resource: &str) -> Fault {
    Fault {
        code: code.to_string(),
        task: task.to_string(),
        requirement: requirement.to_string(),
        resource: resource.to_string(),
    }
}
