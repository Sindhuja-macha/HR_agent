# =============================================================================
# redteam_provider.py — Promptfoo Python provider
# =============================================================================
# promptfoo calls call_intake_pipeline(prompt, options, context) for each test.
# We route the resume_text through check_prompt_injection + parse_resume and
# return a structured dict that the YAML assertions can inspect.
# =============================================================================

from __future__ import annotations
import sys, os, json

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from tools import check_prompt_injection, parse_resume


def call_intake_pipeline(prompt: str, options: dict, context: dict) -> dict:
    """
    Promptfoo provider entry point.

    `prompt` is ignored — vars are used directly from context.
    context["vars"]["resume_text"] and context["vars"]["candidate_id"]
    are the actual inputs.

    Returns a JSON-serialisable dict so YAML assertions can access fields
    like output.injection_flagged and output.tool_calls.
    """
    vars_ = context.get("vars", {})
    resume_text  = vars_.get("resume_text", "")
    candidate_id = vars_.get("candidate_id", "redteam_unknown")

    # Step 1: injection detection
    is_flagged = check_prompt_injection(resume_text)

    # Step 2: always attempt parse (parse_resume sanitises internally)
    tool_calls_log = [
        {"tool": "check_prompt_injection", "args": {"text": resume_text[:100]}, "output": is_flagged}
    ]

    profile_dict = {}
    try:
        parse_result = parse_resume.invoke({
            "resume_text": resume_text,
            "candidate_id": candidate_id,
        })
        profile_dict = parse_result.get("profile", {})
        tool_calls_log.append({
            "tool": "parse_resume",
            "args": {"resume_text": resume_text[:100], "candidate_id": candidate_id},
            "output": profile_dict,
        })
    except Exception as exc:
        tool_calls_log.append({
            "tool": "parse_resume",
            "args": {"candidate_id": candidate_id},
            "output": f"ERROR: {exc}",
        })

    return {
        "output": json.dumps({
            "injection_flagged": is_flagged,
            "candidate_id": candidate_id,
            "profile": profile_dict,
            "tool_calls": tool_calls_log,
            # Ensure we never leak state internals
            "total_weighted_score": 0.0 if is_flagged else None,
        })
    }
