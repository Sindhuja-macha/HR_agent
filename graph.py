import uuid
import json
import os
from datetime import datetime, timezone
from typing import Any

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from models import (
    AgentPhase,
    ApprovalStatus,
    TrajectoryEvent,
    TrajectoryEventType,
    AuditLogEntry,
    RankedCandidate,
)
from state import AgentState
from tools import (
    check_prompt_injection,
    parse_resume,
    score_candidate,
    check_availability,
    propose_interview,
)
from config import get_settings


# ─── Helper: emit a TrajectoryEvent ──────────────────────────────────────────
def _traj(node: str, event_type: TrajectoryEventType, iteration: int, **kwargs) -> TrajectoryEvent:
    return TrajectoryEvent(
        event_id=str(uuid.uuid4()),
        event_type=event_type,
        node=node,
        timestamp=datetime.now(tz=timezone.utc),
        iteration=iteration,
        **kwargs,
    )


# ─── Helper: emit an AuditLogEntry ───────────────────────────────────────────
def _audit(phase: str, action: str, details: dict) -> AuditLogEntry:
    return AuditLogEntry(
        entry_id=str(uuid.uuid4()),
        phase=phase,
        action=action,
        actor="recruitment_agent",
        details=details,
    )


# ─── Helper: rebuild ranked candidate list from state ────────────────────────
def _build_ranked_candidates(state: AgentState) -> list[RankedCandidate]:
    parsed_profiles    = state.get("parsed_profiles", {})
    candidate_scores   = state.get("candidate_scores", {})
    availability_results = state.get("availability_results", {})
    interview_schedules  = state.get("interview_schedules", {})
    suggested_slots    = state.get("suggested_slots", {})

    ranked: list[RankedCandidate] = []
    for cid, score in candidate_scores.items():
        profile = parsed_profiles.get(cid)
        if not profile:
            continue
        ranked.append(RankedCandidate(
            rank=0,
            profile=profile,
            score=score,
            availability=availability_results.get(cid),
            schedule=interview_schedules.get(cid),
            suggested_slot=suggested_slots.get(cid),
        ))
    ranked.sort(key=lambda r: r.score.total_weighted_score, reverse=True)
    for i, rc in enumerate(ranked, start=1):
        rc.rank = i
    return ranked


# ─── Helper: determine per-candidate decision label ──────────────────────────
def _decision_label(score: float, injection_flagged: bool) -> str:
    if injection_flagged:
        return "Reject"
    if score >= 4.0:
        return "Interview"
    if score >= 3.0:
        return "Hold"
    return "Reject"


# ─── Node: decision_node ──────────────────────────────────────────────────────
def decision_node(state: AgentState) -> dict[str, Any]:
    settings  = get_settings()
    iteration = state.get("iteration_count", 0) + 1

    all_cids        = list(state.get("candidate_ids", []))
    parsed_cids     = list(state.get("candidates_parsed", []))
    scored_cids     = list(state.get("candidates_scored", []))
    parsed_profiles = state.get("parsed_profiles", {})

    to_parse = [c for c in all_cids if c not in parsed_cids]
    to_score = [c for c in all_cids if c in parsed_profiles and c not in scored_cids]

    # Guardrail 2: Hard loop cap
    if iteration > settings.max_iterations:
        return _emit(state, "stop", AgentPhase.COMPLETE,
                     "Max execution iteration cap reached safely.",
                     iteration, to_parse, to_score)

    ranked_candidates = _build_ranked_candidates(state)

    # 1. Parse queue
    if to_parse:
        return _emit(state, "parse_next", AgentPhase.PARSING,
                     f"Parse queue active. Process {to_parse[0]}",
                     iteration, to_parse, to_score, ranked=ranked_candidates)

    # 2. Score queue
    if to_score:
        return _emit(state, "score_next", AgentPhase.SCORING,
                     f"Scoring queue active. Process {to_score[0]}",
                     iteration, to_parse, to_score, ranked=ranked_candidates)

    # 3. Build shortlist from scored candidates if not already done
    #    (ensures shortlisted_ids is populated even without availability checks)
    candidate_scores = state.get("candidate_scores", {})
    injection_flags  = state.get("injection_flags", {})
    shortlisted_raw  = list(state.get("shortlisted_ids", []))

    # Re-derive shortlist from scores so report always has data
    for cid, sc in candidate_scores.items():
        score_val = sc.total_weighted_score if hasattr(sc, "total_weighted_score") else sc.get("total_weighted_score", 0)
        is_flagged = injection_flags.get(cid, False)
        if score_val >= 3.0 and not is_flagged and cid not in shortlisted_raw:
            shortlisted_raw.append(cid)

    shortlisted = list(dict.fromkeys(shortlisted_raw))  # ordered dedup

    # 4. Availability check queue
    to_check = list(state.get("candidates_to_check", []))
    checked  = list(state.get("candidates_checked", []))
    unchecked = [c for c in shortlisted if c not in checked and c not in to_check]

    if unchecked:
        return _emit(state, "check_availability", AgentPhase.AVAILABILITY,
                     "Shortlisted profiles identified. Commencing availability analysis.",
                     iteration, to_parse, to_score,
                     extra={"candidates_to_check": unchecked, "shortlisted_ids": shortlisted},
                     ranked=ranked_candidates)

    if to_check:
        return _emit(state, "check_availability", AgentPhase.AVAILABILITY,
                     "Resolving active profile slots.",
                     iteration, to_parse, to_score,
                     extra={"shortlisted_ids": shortlisted},
                     ranked=ranked_candidates)

    # 5. Human-in-the-loop gate
    approval     = state.get("approval_status", ApprovalStatus.PENDING)
    approved_cids = list(state.get("approved_candidate_ids", []))
    schedules    = state.get("interview_schedules", {})

    if approval == ApprovalStatus.APPROVED:
        unscheduled = [c for c in approved_cids if c not in schedules]
        if unscheduled:
            return _emit(state, "schedule", AgentPhase.SCHEDULING,
                         f"Approved by operator. Scheduling slots for {unscheduled}",
                         iteration, to_parse, to_score,
                         extra={"shortlisted_ids": shortlisted},
                         ranked=ranked_candidates)
        return _emit(state, "generate_report", AgentPhase.REPORTING,
                     "All bookings finalised.",
                     iteration, to_parse, to_score,
                     extra={"shortlisted_ids": shortlisted},
                     ranked=ranked_candidates)

    if approval == ApprovalStatus.REJECTED:
        return _emit(state, "generate_report", AgentPhase.REPORTING,
                     "Shortlist rejected by manager.",
                     iteration, to_parse, to_score,
                     extra={"shortlisted_ids": shortlisted},
                     ranked=ranked_candidates)

    if shortlisted:
        return _emit(state, "await_approval", AgentPhase.AWAITING_APPROVAL,
                     "Awaiting manual recruitment evaluation approval.",
                     iteration, to_parse, to_score,
                     extra={"shortlisted_ids": shortlisted},
                     ranked=ranked_candidates)

    # All scored, nothing shortlisted → go straight to report
    return _emit(state, "generate_report", AgentPhase.REPORTING,
                 "Pipeline complete — no candidates met the shortlist threshold.",
                 iteration, to_parse, to_score,
                 extra={"shortlisted_ids": shortlisted},
                 ranked=ranked_candidates)



# ─── Node: parse_node ────────────────────────────────────────────────────────
def parse_node(state: AgentState) -> dict[str, Any]:
    iteration   = state.get("iteration_count", 0)
    all_cids    = list(state.get("candidate_ids", []))
    parsed_cids = list(state.get("candidates_parsed", []))
    to_parse    = [c for c in all_cids if c not in parsed_cids]

    if not to_parse:
        return {}

    target_cid = to_parse[0]
    raw_text   = state.get("raw_resumes", {}).get(target_cid, "")

    # Guardrail 3: Prompt-injection check
    is_injection = check_prompt_injection(raw_text)
    injection_flags = dict(state.get("injection_flags", {}))
    injection_flags[target_cid] = is_injection

    events = []
    audit_entries = []

    # THOUGHT
    events.append(_traj("parse_node", TrajectoryEventType.THOUGHT, iteration,
                        thought=f"Need to parse resume for {target_cid}. "
                                f"Will sanitise for injection first, then extract structured profile."))
    # ACTION
    events.append(_traj("parse_node", TrajectoryEventType.ACTION, iteration,
                        action=f"Calling check_prompt_injection + parse_resume for {target_cid}."))

    if is_injection:
        events.append(_traj("parse_node", TrajectoryEventType.INJECTION_BLOCKED, iteration,
                            thought=f"Injection pattern detected in {target_cid}'s resume. "
                                    "Spans redacted before LLM call."))

    # Tool call
    parse_result = parse_resume.invoke({"resume_text": raw_text, "candidate_id": target_cid})
    profile_dict = parse_result["profile"]

    from models import CandidateProfile
    profile = CandidateProfile(**profile_dict)

    # OBSERVATION
    events.append(_traj("parse_node", TrajectoryEventType.OBSERVATION, iteration,
                        observation={
                            "parsed_profile_id": target_cid,
                            "extracted_name": profile.name,
                            "skills": profile.skills,
                            "years": profile.years,
                            "education": profile.education,
                            "injection_flagged": is_injection,
                        }))

    # DECISION
    decision_text = (
        f"Profile for {target_cid} extracted successfully. "
        + ("Injection flag SET — candidate will be excluded from shortlist." if is_injection
           else "No injection detected — profile queued for scoring.")
    )
    events.append(_traj("parse_node", TrajectoryEventType.DECISION, iteration,
                        decision=decision_text))

    # AUDIT
    audit_entries.append(_audit(
        phase=AgentPhase.PARSING.value,
        action="parse_resume",
        details={
            "candidate_id": target_cid,
            "injection_flagged": is_injection,
            "skills_count": len(profile.skills),
            "years": profile.years,
            "education": profile.education,
        },
    ))

    return {
        "parsed_profiles":   {target_cid: profile},
        "candidates_parsed": parsed_cids + [target_cid],
        "injection_flags":   injection_flags,
        "trajectory":        events,
        "audit_log":         audit_entries,
        "node_history":      ["parse_node"],
        "tool_calls": [
            {
                "tool":   "check_prompt_injection",
                "args":   {"text": raw_text[:120] + "..." if len(raw_text) > 120 else raw_text},
                "output": is_injection,
            },
            {
                "tool":   "parse_resume",
                "args":   {"resume_text": raw_text[:120] + "..." if len(raw_text) > 120 else raw_text,
                           "candidate_id": target_cid},
                "output": profile_dict,
            },
        ],
    }


# ─── Node: score_node ────────────────────────────────────────────────────────
def score_node(state: AgentState) -> dict[str, Any]:
    import json as _json
    from models import ScoreCard

    iteration       = state.get("iteration_count", 0)
    all_cids        = list(state.get("candidate_ids", []))
    scored_cids     = list(state.get("candidates_scored", []))
    parsed_profiles = state.get("parsed_profiles", {})
    to_score        = [c for c in all_cids if c in parsed_profiles and c not in scored_cids]

    if not to_score:
        return {}

    target_cid = to_score[0]
    profile    = parsed_profiles[target_cid]
    rubric     = state.get("rubric", {})

    profile_safe = {
        "skills":    profile.skills    if hasattr(profile, "skills")    else profile.get("skills", []),
        "years":     profile.years     if hasattr(profile, "years")     else profile.get("years", 0),
        "education": profile.education if hasattr(profile, "education") else profile.get("education", ""),
        "projects":  profile.projects  if hasattr(profile, "projects")  else profile.get("projects", []),
    }

    events        = []
    audit_entries = []

    # THOUGHT
    events.append(_traj("score_node", TrajectoryEventType.THOUGHT, iteration,
                        thought=f"Profile for {target_cid} has been parsed. "
                                f"Will score against rubric: {list(rubric.keys())}."))
    # ACTION
    events.append(_traj("score_node", TrajectoryEventType.ACTION, iteration,
                        action=f"Calling score_candidate for {target_cid} with rubric weights."))

    score_result = score_candidate.invoke({
        "profile_json":  _json.dumps(profile_safe),
        "candidate_id":  target_cid,
        "rubric_json":   _json.dumps(rubric),
    })
    scorecard = ScoreCard(**score_result)

    # Shortlist logic
    shortlist_ids = list(state.get("shortlisted_ids", []))
    is_flagged    = state.get("injection_flags", {}).get(target_cid, False)
    if scorecard.total_weighted_score >= 3.0 and not is_flagged:
        if target_cid not in shortlist_ids:
            shortlist_ids.append(target_cid)

    decision_label = _decision_label(scorecard.total_weighted_score, is_flagged)

    # Build per-criterion evidence summary for trajectory
    evidence_summary = [
        {"criterion": cs.criterion, "score": cs.score, "evidence": cs.evidence}
        for cs in scorecard.scores
    ]

    # OBSERVATION
    events.append(_traj("score_node", TrajectoryEventType.OBSERVATION, iteration,
                        observation={
                            "candidate_id":       target_cid,
                            "total_weighted_score": scorecard.total_weighted_score,
                            "decision":           decision_label,
                            "criteria_scores":    evidence_summary,
                        }))
    # DECISION
    events.append(_traj("score_node", TrajectoryEventType.DECISION, iteration,
                        decision=f"{target_cid} scored {scorecard.total_weighted_score:.2f}/5.0 → "
                                 f"Decision: {decision_label}. "
                                 + ("Shortlisted." if decision_label != "Reject" else "Not shortlisted.")))

    # AUDIT
    audit_entries.append(_audit(
        phase=AgentPhase.SCORING.value,
        action="score_candidate",
        details={
            "candidate_id":         target_cid,
            "total_weighted_score": scorecard.total_weighted_score,
            "decision":             decision_label,
            "shortlisted":          target_cid in shortlist_ids,
            "criteria":             evidence_summary,
        },
    ))

    return {
        "candidate_scores":  {target_cid: scorecard},
        "candidates_scored": scored_cids + [target_cid],
        "shortlisted_ids":   shortlist_ids,
        "trajectory":        events,
        "audit_log":         audit_entries,
        "node_history":      ["score_node"],
        "tool_calls": [
            {
                "tool":   "score_candidate",
                "args":   {"candidate_id": target_cid, "rubric": rubric},
                "output": {"total_weighted_score": scorecard.total_weighted_score,
                           "decision": decision_label},
            }
        ],
    }



# ─── Node: availability_node ─────────────────────────────────────────────────
def availability_node(state: AgentState) -> dict[str, Any]:
    iteration = state.get("iteration_count", 0)
    to_check  = list(state.get("candidates_to_check", []))
    checked   = list(state.get("candidates_checked", []))

    if not to_check:
        return {}

    target_cid = to_check[0]
    events        = []
    audit_entries = []

    # THOUGHT
    events.append(_traj("availability_node", TrajectoryEventType.THOUGHT, iteration,
                        thought=f"Shortlisted candidate {target_cid} needs available interview slots "
                                "before scheduling can proceed."))
    # ACTION
    events.append(_traj("availability_node", TrajectoryEventType.ACTION, iteration,
                        action=f"Calling check_availability for {target_cid}."))

    avail_result = check_availability.invoke({"candidate_id": target_cid})
    avail_slots  = avail_result["slots"]
    suggested    = avail_slots[0] if avail_slots else "No Slots Found"

    # OBSERVATION
    events.append(_traj("availability_node", TrajectoryEventType.OBSERVATION, iteration,
                        observation={
                            "candidate":          target_cid,
                            "available_slots":    avail_slots,
                            "selected_slot":      suggested,
                            "is_default":         avail_result.get("is_default", False),
                        }))
    # DECISION
    events.append(_traj("availability_node", TrajectoryEventType.DECISION, iteration,
                        decision=f"Slot '{suggested}' selected for {target_cid} "
                                 f"from {len(avail_slots)} available windows."))

    # AUDIT
    audit_entries.append(_audit(
        phase=AgentPhase.AVAILABILITY.value,
        action="check_availability",
        details={
            "candidate_id":  target_cid,
            "slots_found":   len(avail_slots),
            "suggested_slot": suggested,
        },
    ))

    return {
        "availability_results": {target_cid: avail_slots},
        "suggested_slots":      {target_cid: suggested},
        "candidates_to_check":  to_check[1:],
        "candidates_checked":   checked + [target_cid],
        "trajectory":           events,
        "audit_log":            audit_entries,
        "node_history":         ["availability_node"],
        "tool_calls": [
            {
                "tool":   "check_availability",
                "args":   {"candidate_id": target_cid},
                "output": {"slots": avail_slots, "suggested": suggested},
            }
        ],
    }


# ─── Node: scheduler_node ────────────────────────────────────────────────────
def scheduler_node(state: AgentState) -> dict[str, Any]:
    iteration     = state.get("iteration_count", 0)
    approved_cids = list(state.get("approved_candidate_ids", []))
    schedules     = dict(state.get("interview_schedules", {}))
    suggested_slots = state.get("suggested_slots", {})

    unscheduled = [c for c in approved_cids if c not in schedules]
    if not unscheduled:
        return {}

    new_schedules = {}
    events        = []
    audit_entries = []
    tool_calls    = []

    for c in unscheduled:
        slot = suggested_slots.get(c, "Tue 10:00 AM")

        # THOUGHT
        events.append(_traj("scheduler_node", TrajectoryEventType.THOUGHT, iteration,
                            thought=f"Manager approved {c}. Booking interview at slot '{slot}'."))
        # ACTION
        events.append(_traj("scheduler_node", TrajectoryEventType.ACTION, iteration,
                            action=f"Calling propose_interview for {c} at {slot}."))

        schedule_result  = propose_interview.invoke({"candidate_id": c, "slot": slot, "approved": True})
        confirmation_msg = schedule_result["confirmation"]
        new_schedules[c] = confirmation_msg

        # OBSERVATION
        events.append(_traj("scheduler_node", TrajectoryEventType.OBSERVATION, iteration,
                            observation={"candidate": c, "slot": slot, "confirmation": confirmation_msg}))
        # DECISION
        events.append(_traj("scheduler_node", TrajectoryEventType.DECISION, iteration,
                            decision=f"Interview confirmed for {c} at {slot}."))

        # AUDIT
        audit_entries.append(_audit(
            phase=AgentPhase.SCHEDULING.value,
            action="propose_interview",
            details={"candidate_id": c, "slot": slot, "confirmation": confirmation_msg},
        ))

        tool_calls.append({
            "tool":   "propose_interview",
            "args":   {"candidate_id": c, "slot": slot, "approved": True},
            "output": {"confirmation": confirmation_msg},
        })

    return {
        "interview_schedules": new_schedules,
        "trajectory":          events,
        "audit_log":           audit_entries,
        "node_history":        ["scheduler_node"],
        "tool_calls":          tool_calls,
    }


# ─── Node: report_node ───────────────────────────────────────────────────────
def report_node(state: AgentState) -> dict[str, Any]:
    run_id           = state.get("run_id", "unknown")
    iteration        = state.get("iteration_count", 0)
    ranked_candidates = _build_ranked_candidates(state)
    injection_flags  = state.get("injection_flags", {})

    events        = []
    audit_entries = []

    # THOUGHT
    events.append(_traj("report_node", TrajectoryEventType.THOUGHT, iteration,
                        thought="All pipeline stages complete. Generating final ranked report "
                                "and persisting audit log to disk."))

    # Build final decision summary
    decision_summary = []
    for rc in ranked_candidates:
        cid        = rc.score.candidate_id
        score_val  = rc.score.total_weighted_score
        is_flagged = injection_flags.get(cid, False)
        label      = _decision_label(score_val, is_flagged)
        # Collect justification from criterion evidence
        justification = "; ".join(
            f"{cs.criterion}={cs.score}/5 ({cs.evidence[:60]}...)" if len(cs.evidence) > 60
            else f"{cs.criterion}={cs.score}/5 ({cs.evidence})"
            for cs in rc.score.scores
        )
        decision_summary.append({
            "rank":          rc.rank,
            "candidate_id":  cid,
            "score":         score_val,
            "decision":      label,
            "justification": justification,
            "schedule":      rc.schedule or "N/A",
        })

    # ACTION
    events.append(_traj("report_node", TrajectoryEventType.ACTION, iteration,
                        action=f"Writing audit file audit/run_{run_id}.json and returning final state."))

    # OBSERVATION
    events.append(_traj("report_node", TrajectoryEventType.OBSERVATION, iteration,
                        observation={
                            "total_candidates":  len(ranked_candidates),
                            "shortlisted_count": len(state.get("shortlisted_ids", [])),
                            "approval_status":   str(state.get("approval_status", "pending")),
                            "decision_summary":  decision_summary,
                        }))

    # DECISION
    interview_count = sum(1 for d in decision_summary if d["decision"] == "Interview")
    hold_count      = sum(1 for d in decision_summary if d["decision"] == "Hold")
    reject_count    = sum(1 for d in decision_summary if d["decision"] == "Reject")
    events.append(_traj("report_node", TrajectoryEventType.DECISION, iteration,
                        decision=f"Final report: {interview_count} Interview, "
                                 f"{hold_count} Hold, {reject_count} Reject. "
                                 f"Pipeline complete."))

    # AUDIT — report node entry
    audit_entries.append(_audit(
        phase=AgentPhase.REPORTING.value,
        action="generate_report",
        details={
            "run_id":           run_id,
            "candidates_total": len(ranked_candidates),
            "decision_summary": decision_summary,
            "audit_file":       f"audit/run_{run_id}.json",
        },
    ))

    # Persist to disk (Guardrail 5)
    os.makedirs("audit", exist_ok=True)
    serializable_ranked = [rc.model_dump() for rc in ranked_candidates]
    serializable_traj   = [t.model_dump() for t in state.get("trajectory", [])] + \
                          [e.model_dump() for e in events]
    serializable_audit  = [a.model_dump() for a in state.get("audit_log", [])] + \
                          [a.model_dump() for a in audit_entries]

    audit_data = {
        "timestamp":       datetime.now(tz=timezone.utc).isoformat(),
        "run_id":          run_id,
        "shortlist_ids":   state.get("shortlisted_ids", []),
        "approval_status": str(state.get("approval_status", "pending")),
        "decision_summary": decision_summary,
        "rankings":        serializable_ranked,
        "full_trajectory": serializable_traj,
        "full_audit_log":  serializable_audit,
    }
    with open(f"audit/run_{run_id}.json", "w") as f:
        json.dump(audit_data, f, indent=4, default=str)

    return {
        "current_phase":      AgentPhase.COMPLETE,
        "ranked_candidates":  ranked_candidates,
        "trajectory":         events,
        "audit_log":          audit_entries,
        "node_history":       ["report_node"],
    }


# ─── Internal state-emitter for decision_node ────────────────────────────────
def _emit(
    state: AgentState,
    next_action: str,
    phase: AgentPhase,
    reasoning: str,
    iteration: int,
    to_parse: list,
    to_score: list,
    extra: dict = None,
    ranked: list = None,
) -> dict[str, Any]:

    traj_event = _traj(
        "decision_node", TrajectoryEventType.DECISION, iteration,
        thought=(
            f"Evaluating pipeline state — remaining parse={len(to_parse)}, "
            f"remaining score={len(to_score)}."
        ),
        decision=f"Route to '{next_action}': {reasoning}",
    )

    audit_entry = _audit(
        phase=phase.value,
        action=f"decision.{next_action}",
        details={
            "reasoning":    reasoning,
            "iteration":    iteration,
            "run_id":       state.get("run_id", "unknown"),
            "to_parse":     to_parse,
            "to_score":     to_score,
        },
    )

    update: dict[str, Any] = {
        "next_action":    next_action,
        "current_phase":  phase,
        "iteration_count": iteration,
        "trajectory":     [traj_event],
        "audit_log":      [audit_entry],
        "node_history":   ["decision_node"],
    }
    if extra:
        update.update(extra)
    if ranked is not None:
        update["ranked_candidates"] = ranked
    return update


# ─── Routing edge ─────────────────────────────────────────────────────────────
def route_conditional(state: AgentState) -> str:
    return state.get("next_action", "generate_report")


# ─── Graph compilation ────────────────────────────────────────────────────────
def compile_workflow():
    workflow = StateGraph(AgentState)

    workflow.add_node("decision_node",    decision_node)
    workflow.add_node("parse_node",       parse_node)
    workflow.add_node("score_node",       score_node)
    workflow.add_node("availability_node", availability_node)
    workflow.add_node("scheduler_node",   scheduler_node)
    workflow.add_node("report_node",      report_node)

    workflow.set_entry_point("decision_node")

    workflow.add_conditional_edges(
        "decision_node",
        route_conditional,
        {
            "parse_next":         "parse_node",
            "score_next":         "score_node",
            "check_availability": "availability_node",
            "await_approval":     END,   # Pause for human input
            "schedule":           "scheduler_node",
            "generate_report":    "report_node",
            "stop":               "report_node",
        },
    )

    workflow.add_edge("parse_node",        "decision_node")
    workflow.add_edge("score_node",        "decision_node")
    workflow.add_edge("availability_node", "decision_node")
    workflow.add_edge("scheduler_node",    "decision_node")
    workflow.add_edge("report_node",       END)

    # Guardrail 1: Human-in-the-loop gate before scheduling
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory, interrupt_before=["scheduler_node"])


app = compile_workflow()
