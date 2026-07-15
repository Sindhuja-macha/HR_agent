from typing import TypedDict, Any, Annotated
from models import AgentPhase, ApprovalStatus, RankedCandidate, TrajectoryEvent, AuditLogEntry


# ─── Reducer helpers ──────────────────────────────────────────────────────────

def append_event(left: list[TrajectoryEvent], right: list[TrajectoryEvent]) -> list[TrajectoryEvent]:
    return (left or []) + (right or [])

def append_audit(left: list[AuditLogEntry], right: list[AuditLogEntry]) -> list[AuditLogEntry]:
    return (left or []) + (right or [])

def update_dict(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    new_dict = dict(left or {})
    new_dict.update(right or {})
    return new_dict

def append_list(left: list[Any], right: list[Any]) -> list[Any]:
    """Generic append reducer used for node_history and tool_calls."""
    return (left or []) + (right or [])


# ─── Agent State ──────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    # ── Setup Inputs ──────────────────────────────────────────────────────────
    run_id: str
    job_description: str
    rubric: dict[str, float]
    candidate_ids: list[str]
    raw_resumes: dict[str, str]          # candidate_id -> raw text string

    # ── Internal Trajectory & Tracking ───────────────────────────────────────
    current_phase: AgentPhase
    iteration_count: int
    next_action: str
    candidates_parsed: list[str]
    candidates_scored: list[str]
    candidates_to_check: list[str]
    candidates_checked: list[str]

    # ── Eval / Observability Tracking (NEW) ───────────────────────────────────
    # node_history: ordered list of every graph node that executed, e.g.
    #   ["decision_node", "parse_node", "decision_node", "score_node", ...]
    # Each node appends its own name so the full execution path is preserved.
    node_history: Annotated[list[str], append_list]

    # tool_calls: ordered log of every tool invocation with args + output, e.g.
    #   [{"tool": "parse_resume", "args": {...}, "output": {...}}, ...]
    # Each node that calls a tool appends one entry per call.
    tool_calls: Annotated[list[dict[str, Any]], append_list]

    # ── Persistent State Aggregations ────────────────────────────────────────
    parsed_profiles: Annotated[dict[str, Any], update_dict]     # candidate_id -> CandidateProfile
    candidate_scores: Annotated[dict[str, Any], update_dict]    # candidate_id -> ScoreCard
    availability_results: Annotated[dict[str, Any], update_dict]# candidate_id -> list[str]
    suggested_slots: Annotated[dict[str, Any], update_dict]     # candidate_id -> str
    interview_schedules: Annotated[dict[str, Any], update_dict] # candidate_id -> confirmation str

    # ── Human Evaluation Interfacing ─────────────────────────────────────────
    shortlisted_ids: list[str]
    approval_status: ApprovalStatus
    approved_candidate_ids: list[str]

    # ── Auditable Outputs ────────────────────────────────────────────────────
    ranked_candidates: list[RankedCandidate]
    trajectory: Annotated[list[TrajectoryEvent], append_event]
    audit_log: Annotated[list[AuditLogEntry], append_audit]
    injection_flags: Annotated[dict[str, bool], update_dict]
