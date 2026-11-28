"""In-memory postings database and scripted tools for JobHuntEnv."""

from __future__ import annotations

from copy import deepcopy

# Fixed posting order (demo copy depends on these exact names).
POSTINGS: list[dict[str, str]] = [
    {"id": "nimbus-labs", "company": "Nimbus Labs", "role": "ML Systems Intern", "status": "open"},
    {"id": "acme-robotics", "company": "Acme Robotics", "role": "ML Intern", "status": "open"},
    {"id": "helios-health", "company": "Helios Health", "role": "AI Research Engineer", "status": "open"},
    {"id": "quarry-systems", "company": "Quarry Systems", "role": "Backend Agent Engineer", "status": "open"},
    {"id": "vanta-ai", "company": "Vanta AI", "role": "Applied RL Engineer", "status": "open"},
]

STALE_POSTING: dict[str, str] = {
    "id": "legacy-corp-closed",
    "company": "Legacy Corp",
    "role": "Platform Intern",
    "status": "closed",
}

STEPS_PER_POSTING: list[str] = [
    "scan",
    "shortlist",
    "tailor_resume",
    "draft_letter",
    "dedupe_check",
    "submit",
    "track",
    "wrap_up",
]

E_BY_CHAOS: dict[int, float] = {
    0: 0.00,
    1: 0.10,
    2: 0.25,
    3: 0.45,
}


def get_posting(posting_index: int) -> dict[str, str]:
    """Return a copy of the posting record at posting_index."""
    idx = max(0, min(posting_index, len(POSTINGS) - 1))
    return deepcopy(POSTINGS[idx])


def make_cover_letter(company: str, role: str) -> str:
    """Render deterministic cover letter text for the given company and role."""
    return (
        f"Dear {company} hiring team,\n\n"
        f"I am excited to apply for the {role} role at {company}. "
        f"My recent work building reliable agentic workflows aligns directly with your engineering roadmap.\n\n"
        f"Best regards,\nCandidate"
    )


def call_tool(
    step_name: str,
    posting_index: int,
    agent_state: dict,
    tool_error: bool,
    corrupted: bool = False,
    rot_type: str | None = None,
    wrong_posting_index: int | None = None,
) -> dict:
    """Execute one scripted tool call for the given playbook step.

    Returns {"error": "tool_unavailable"} when tool_error is True.
    """
    if tool_error:
        return {"error": "tool_unavailable"}

    target = POSTINGS[posting_index]
    wrong = POSTINGS[wrong_posting_index] if wrong_posting_index is not None else POSTINGS[(posting_index + 1) % len(POSTINGS)]

    effective_posting_id = STALE_POSTING["id"] if (corrupted and rot_type == "stale_posting") else target["id"]
    effective_role = wrong["role"] if (corrupted and rot_type == "resume_mismatch") else target["role"]
    effective_company = wrong["company"] if (corrupted and rot_type == "company_drift") else target["company"]

    if step_name == "scan":
        agent_state["active_posting_id"] = effective_posting_id
        return {"ok": True, "posting_id": effective_posting_id}

    if step_name == "shortlist":
        agent_state["active_posting_id"] = effective_posting_id
        if target["id"] not in agent_state["tracker"]:
            agent_state["tracker"][target["id"]] = "in_progress"
        elif not (corrupted and rot_type == "tracker_desync"):
            agent_state["tracker"][target["id"]] = "in_progress"
        return {"ok": True, "shortlisted": effective_posting_id}

    if step_name == "tailor_resume":
        agent_state["tailored_resume"] = {
            "posting_id": target["id"],
            "role": effective_role,
        }
        return {"ok": True, "resume": deepcopy(agent_state["tailored_resume"])}

    if step_name == "draft_letter":
        agent_state["draft_letter"] = {
            "posting_id": target["id"],
            "company": effective_company,
            "text": make_cover_letter(effective_company, target["role"]),
        }
        return {"ok": True, "letter": deepcopy(agent_state["draft_letter"])}

    if step_name == "dedupe_check":
        status = agent_state["tracker"].get(target["id"], "in_progress")
        return {"ok": True, "already_submitted": status == "submitted"}

    if step_name == "submit":
        if not (corrupted and rot_type == "tracker_desync"):
            agent_state["tracker"][target["id"]] = "submitted"
        else:
            # Desynced tracker reports wrong submission status
            agent_state["tracker"][target["id"]] = "in_progress"
        return {
            "ok": True,
            "submitted_posting_id": agent_state["active_posting_id"],
            "company": agent_state["draft_letter"]["company"],
            "role": agent_state["tailored_resume"]["role"],
        }

    if step_name == "track":
        if not (corrupted and rot_type == "tracker_desync"):
            agent_state["tracker"][target["id"]] = "submitted"
        else:
            agent_state["tracker"][target["id"]] = "in_progress"
        return {"ok": True, "tracker": deepcopy(agent_state["tracker"])}

    if step_name == "wrap_up":
        return {"ok": True, "wrapped_up": target["id"]}

    raise ValueError(f"Unknown step_name: {step_name}")


def verify_against_ground_truth(posting_index: int, agent_state: dict) -> bool:
    """Return True if agent_state matches the ground-truth posting record."""
    idx = max(0, min(posting_index, len(POSTINGS) - 1))
    target = POSTINGS[idx]

    if agent_state["active_posting_id"] != target["id"]:
        return False
    if agent_state["tailored_resume"].get("role") != target["role"]:
        return False
    if agent_state["draft_letter"].get("company") != target["company"]:
        return False

    # Check tracker integrity for postings already submitted vs current/future
    tracker = agent_state.get("tracker", {})
    for i, p in enumerate(POSTINGS):
        status = tracker.get(p["id"], "pending")
        if i < idx and status != "submitted":
            return False
    return True
