//! Loop state carried in the graph.
//!
//! The caller saves this object. The graph does not choose a file or a database.

use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tier {
    Light,
    Standard,
    Rigorous,
}

impl Tier {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Light => "light",
            Self::Standard => "standard",
            Self::Rigorous => "rigorous",
        }
    }

    pub(crate) fn rank(self) -> u8 {
        match self {
            Self::Light => 0,
            Self::Standard => 1,
            Self::Rigorous => 2,
        }
    }

    pub(crate) fn parse(value: &str) -> Option<Self> {
        match value {
            "light" => Some(Self::Light),
            "standard" => Some(Self::Standard),
            "rigorous" => Some(Self::Rigorous),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ApprovalMode {
    Auto,
    Combined,
    Separate,
}

impl ApprovalMode {
    fn rank(self) -> u8 {
        match self {
            Self::Auto => 0,
            Self::Combined => 1,
            Self::Separate => 2,
        }
    }

    pub(crate) fn parse(value: &str) -> Option<Self> {
        match value {
            "auto" => Some(Self::Auto),
            "combined" => Some(Self::Combined),
            "separate" => Some(Self::Separate),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage {
    Clarify,
    Explore,
    Spec,
    Plan,
    Critic,
    Approve,
    Execute,
    Verify,
    Accept,
}

impl Stage {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Clarify => "clarify",
            Self::Explore => "explore",
            Self::Spec => "spec",
            Self::Plan => "plan",
            Self::Critic => "critic",
            Self::Approve => "approve",
            Self::Execute => "execute",
            Self::Verify => "verify",
            Self::Accept => "accept",
        }
    }

    pub(crate) fn parse(value: &str) -> Option<Self> {
        match value {
            "clarify" => Some(Self::Clarify),
            "explore" => Some(Self::Explore),
            "spec" => Some(Self::Spec),
            "plan" => Some(Self::Plan),
            "critic" => Some(Self::Critic),
            "approve" => Some(Self::Approve),
            "execute" => Some(Self::Execute),
            "verify" => Some(Self::Verify),
            "accept" => Some(Self::Accept),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Growth {
    Requirements,
    PlanSize,
    BlockingScope,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Facts {
    pub(crate) code_change: bool,
    pub(crate) side_effect: bool,
    pub(crate) irreversible: bool,
    pub(crate) multi_requirement: bool,
    pub(crate) multi_system: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct Policy {
    pub(crate) floor: Option<Tier>,
    pub(crate) retries: u32,
    pub(crate) explorers: u32,
    pub(crate) tokens: u32,
    pub(crate) time_secs: u32,
    pub(crate) auto_accept: bool,
    pub(crate) approval: Option<ApprovalMode>,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            floor: None,
            retries: 3,
            explorers: 4,
            tokens: 64_000,
            time_secs: 600,
            auto_accept: true,
            approval: None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Intent {
    pub(crate) goal: bool,
    pub(crate) constraints: bool,
    pub(crate) done: bool,
    pub(crate) out_of_scope: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct CriterionSpec {
    pub(crate) method: String,
}

#[derive(Clone, Debug)]
pub(crate) struct Requirement {
    pub(crate) id: String,
    pub(crate) business: bool,
    pub(crate) criteria: Vec<CriterionSpec>,
}

#[derive(Clone, Debug)]
pub(crate) struct Spec {
    pub(crate) generation: u32,
    pub(crate) goal: String,
    pub(crate) done: String,
    pub(crate) requirements: Vec<Requirement>,
}

#[derive(Clone, Debug)]
pub(crate) struct Task {
    pub(crate) id: String,
    pub(crate) requirements: Vec<String>,
    pub(crate) verification: String,
    pub(crate) resources: Vec<String>,
    pub(crate) depends_on: Vec<String>,
    pub(crate) parallel: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct Plan {
    pub(crate) generation: u32,
    pub(crate) tasks: Vec<Task>,
}

#[derive(Clone, Debug)]
pub(crate) struct FindingFact {
    pub(crate) evidence: String,
}

#[derive(Clone, Debug)]
pub(crate) struct Finding {
    pub(crate) angle: String,
    pub(crate) facts: Vec<FindingFact>,
    pub(crate) options: Vec<String>,
    pub(crate) risks: Vec<String>,
    pub(crate) questions: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Brief {
    pub(crate) facts: Vec<(String, String)>,
    pub(crate) options: Vec<String>,
    pub(crate) risks: Vec<String>,
    pub(crate) questions: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WorkerStatus {
    Running,
    Done,
    Blocked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlockKind {
    Technical,
    NeedsUser,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DeviationClass {
    Detail,
    Deferred,
    Blocking,
}

impl DeviationClass {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Detail => "detail",
            Self::Deferred => "deferred",
            Self::Blocking => "blocking",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConflictKind {
    Mechanical,
    Decision,
}

#[derive(Clone, Debug)]
pub(crate) struct Worker {
    pub(crate) id: String,
    pub(crate) status: WorkerStatus,
    pub(crate) block: Option<BlockKind>,
    pub(crate) attempts: u32,
    pub(crate) deviation: Option<DeviationClass>,
    pub(crate) conflict: Option<ConflictKind>,
    pub(crate) resolved: bool,
    pub(crate) options: Vec<String>,
    pub(crate) recommendation: String,
}

#[derive(Clone, Debug)]
pub(crate) struct Deviation {
    pub(crate) class: DeviationClass,
    pub(crate) worker: String,
}

#[derive(Clone, Debug)]
pub(crate) struct Evidence {
    pub(crate) id: String,
    pub(crate) method: String,
    pub(crate) passing: bool,
    pub(crate) reference: String,
}

#[derive(Clone, Debug)]
pub(crate) struct Fault {
    pub(crate) code: String,
    pub(crate) task: String,
    pub(crate) requirement: String,
    pub(crate) resource: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Findings {
    Absent,
    Present,
}

#[derive(Clone, Debug)]
pub(crate) struct LoopState {
    pub(crate) proposed: Tier,
    pub(crate) tier: Option<Tier>,
    pub(crate) facts: Facts,
    pub(crate) user_tier: Option<Tier>,
    pub(crate) policy: Policy,
    pub(crate) stage: Option<Stage>,
    pub(crate) intent: Intent,
    pub(crate) clarify_blocked: bool,
    pub(crate) unfamiliar: bool,
    pub(crate) explore_requested: bool,
    pub(crate) clarify_stalled: bool,
    pub(crate) findings: Findings,
    pub(crate) finding_rows: Vec<Finding>,
    pub(crate) brief: Option<Brief>,
    pub(crate) spec: Option<Spec>,
    pub(crate) required_spec_generation: u32,
    pub(crate) plan: Option<Plan>,
    pub(crate) critic_seen: u32,
    pub(crate) critic_faults: Vec<Fault>,
    pub(crate) spec_approved: bool,
    pub(crate) plan_approved: bool,
    pub(crate) spec_approved_separate: bool,
    pub(crate) approved_commit: Option<String>,
    pub(crate) head: Option<String>,
    pub(crate) workers: Vec<Worker>,
    pub(crate) deviations: Vec<Deviation>,
    pub(crate) open_questions: bool,
    pub(crate) reviewer_ran: bool,
    pub(crate) reviewer_blocking: bool,
    pub(crate) in_scope: bool,
    pub(crate) irreversible_happened: bool,
    pub(crate) tests_passed: bool,
    pub(crate) spec_checked: bool,
    pub(crate) criteria: Vec<Evidence>,
    pub(crate) user_accepted: bool,
    pub(crate) verification_failed: bool,
    pub(crate) resubmitted: bool,
    pub(crate) growth: Option<Growth>,
}

pub(crate) enum ReadError {
    Type,
    Cap,
    Findings,
}

impl LoopState {
    pub(crate) fn tier(&self) -> Tier {
        self.tier.unwrap_or(self.proposed)
    }

    pub(crate) fn read(value: &Value) -> Result<Self, ReadError> {
        let Some(root) = value.as_object() else {
            return Err(ReadError::Type);
        };
        let raw = if let Some(step) = root.get("step").and_then(Value::as_object) {
            step.get("loop").unwrap_or(&Value::Null)
        } else {
            root.get("loop").unwrap_or(&Value::Null)
        };
        let Some(obj) = raw.as_object() else {
            return Err(ReadError::Type);
        };
        super::parse::parse_loop(obj)
    }
}

pub(crate) fn tier_max(left: Tier, right: Tier) -> Tier {
    if left.rank() >= right.rank() {
        left
    } else {
        right
    }
}

pub(crate) fn approval_max(left: ApprovalMode, right: ApprovalMode) -> ApprovalMode {
    if left.rank() >= right.rank() {
        left
    } else {
        right
    }
}
