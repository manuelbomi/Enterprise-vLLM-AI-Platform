"""
examples/maintenance_ops.py — Maintenance & Operations AI Assistant

WHAT THIS EXAMPLE SHOWS
------------------------
This script demonstrates how maintenance and operations teams use the Enterprise
vLLM AI Platform to respond faster to incidents, generate consistent runbooks,
and hand over shifts without losing critical information.

Operations teams — both IT and industrial/plant operations — deal with:
  - Incidents that require immediate investigation and clear remediation steps.
  - Equipment faults where the right diagnostic procedure depends on the symptoms.
  - Runbooks that must be written, kept up to date, and followed exactly.
  - Shift handovers where missing information causes the next shift to repeat work.

An LLM helps because:
  - It can structure chaotic incident descriptions into actionable steps.
  - It applies consistent formatting to runbooks so anyone can follow them.
  - It captures the full context of a shift in a standard, searchable format.
  - It suggests diagnostic steps based on symptoms, drawing on its training data
    which includes technical documentation, support forums and engineering guides.

IMPORTANT LIMITATION
--------------------
AI suggestions for equipment troubleshooting are starting points, not authority.
Always verify AI-suggested actions against the official equipment manual before
acting, especially for safety-critical or high-voltage equipment.

RUNNING THIS EXAMPLE
--------------------
  pip install requests
  python examples/maintenance_ops.py
"""

import requests

BASE_URL = "http://localhost:8080"


# ---------------------------------------------------------------------------
# AUTHENTICATION HELPERS
# ---------------------------------------------------------------------------

def get_token(username: str, role: str, department: str) -> str:
    """Authenticate with the platform and return a JWT access token."""
    response = requests.post(
        f"{BASE_URL}/v1/auth/token",
        json={"username": username, "role": role, "department": department},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()["access_token"]


def chat(token: str, model: str, messages: list[dict], max_tokens: int = 600) -> str:
    """Send a chat request to the AI platform and return the response text."""
    response = requests.post(
        f"{BASE_URL}/v1/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "model":       model,
            "messages":    messages,
            "max_tokens":  max_tokens,
            "temperature": 0.1,  # low: ops needs consistent, predictable responses
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# OPS USE CASE 1 — INCIDENT ANALYSER
# ---------------------------------------------------------------------------

def analyze_incident(
    token: str,
    incident_description: str,
    system_name: str,
) -> str:
    """
    Analyse an incident description and return a root cause analysis with
    remediation steps.

    Business scenario
    ~~~~~~~~~~~~~~~~~
    At 2am the on-call engineer gets paged.  The monitoring system says the
    order processing service is down.  Under pressure, with no time to think
    through the problem systematically, the engineer pastes the incident
    description into the AI and immediately gets: a structured RCA, ordered
    remediation steps, and tips on what to check to confirm the fix worked.

    This is not a replacement for engineering judgment — it is a structured
    starting point that reduces the time from incident to resolution.

    Parameters
    ----------
    token                : Valid ops JWT token.
    incident_description : Free-text description of what went wrong, including
                           any error messages, timestamps and observable symptoms.
    system_name          : The name of the affected system (e.g. "Order API",
                           "Conveyor Belt #3", "HVAC Unit B").

    Returns
    -------
    A structured incident analysis: Likely Root Cause, Immediate Actions,
    Verification Steps, and Prevention Recommendation.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are a senior operations engineer and incident commander. "
                "Analyse incidents systematically and calmly. "
                "Structure your response as:\n"
                "LIKELY ROOT CAUSE: [your best assessment]\n"
                "IMMEDIATE ACTIONS (in order):\n1. [action]\n2. [action]\n...\n"
                "HOW TO VERIFY THE FIX: [specific checks to confirm resolution]\n"
                "PREVENTION RECOMMENDATION: [1-2 sentences on how to prevent recurrence]\n"
                "Be specific. Use the system name throughout."
            ),
        },
        {
            "role": "user",
            "content": (
                f"System affected: {system_name}\n\n"
                f"Incident description:\n{incident_description}"
            ),
        },
    ]
    return chat(token, model="general", messages=messages, max_tokens=600)


# ---------------------------------------------------------------------------
# OPS USE CASE 2 — RUNBOOK GENERATOR
# ---------------------------------------------------------------------------

def generate_runbook(
    token: str,
    procedure_name: str,
    steps_description: str,
) -> str:
    """
    Generate a formatted runbook from a brief description of a procedure.

    Business scenario
    ~~~~~~~~~~~~~~~~~
    The ops team knows how to do a database failover — they've done it before.
    But the steps live only in one engineer's head.  When that engineer is on
    holiday and the database needs to fail over, the on-call team has no guide.
    The AI takes a rough description of the procedure and formats it as a
    proper, numbered runbook with safety checks, rollback instructions and
    expected outcomes at each step.

    Parameters
    ----------
    token              : Valid ops JWT token.
    procedure_name     : Name of the procedure, e.g. "PostgreSQL Primary Failover".
    steps_description  : A rough description of the steps in any format.

    Returns
    -------
    A formatted runbook with: Overview, Prerequisites, Step-by-step procedure
    (numbered, with expected outcome per step), Rollback procedure, and
    Post-procedure verification.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are a senior Site Reliability Engineer writing operational runbooks. "
                "Runbooks must be clear enough for a junior engineer to follow at 3am. "
                "Format:\n"
                "RUNBOOK: [procedure name]\n"
                "OVERVIEW: [1-2 sentences]\n"
                "PREREQUISITES: [bullet list of what must be true before starting]\n"
                "ESTIMATED TIME: [your estimate]\n"
                "PROCEDURE:\n  Step 1: [action] → Expected outcome: [what you should see]\n"
                "  Step 2: ...\n"
                "ROLLBACK PROCEDURE:\n  Step 1: ...\n"
                "POST-PROCEDURE CHECKS: [bullet list]\n"
                "ESCALATION: [who to call if the runbook fails]"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Create a runbook for: {procedure_name}\n\n"
                f"Procedure description:\n{steps_description}"
            ),
        },
    ]
    return chat(token, model="general", messages=messages, max_tokens=800)


# ---------------------------------------------------------------------------
# OPS USE CASE 3 — EQUIPMENT TROUBLESHOOTER
# ---------------------------------------------------------------------------

def troubleshoot_equipment(
    token: str,
    equipment_name: str,
    symptoms: str,
) -> str:
    """
    Provide a systematic diagnostic checklist for equipment showing given symptoms.

    Business scenario
    ~~~~~~~~~~~~~~~~~
    A maintenance engineer arrives at a conveyor belt that has stopped.
    They have the symptoms (unusual noise before stopping, motor fault light on,
    belt tension feels loose).  Instead of flipping through a 300-page manual,
    they describe the symptoms to the AI and get a logical, ordered diagnostic
    checklist that covers the most likely causes first.

    IMPORTANT: Always verify AI-suggested diagnostic steps against the official
    equipment manual and safety procedures before performing any work.

    Parameters
    ----------
    token          : Valid ops/maintenance JWT token.
    equipment_name : The specific equipment, e.g. "Conveyor Belt #3 (Siemens S7)".
    symptoms       : Description of the fault symptoms.

    Returns
    -------
    A prioritised diagnostic checklist with safety notes.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are an experienced maintenance engineer and equipment specialist. "
                "Provide systematic diagnostic checklists based on symptoms. "
                "Always put safety checks first. Order from most likely cause to least. "
                "Format:\n"
                "SAFETY FIRST: [any safety precautions before touching the equipment]\n"
                "LIKELY CAUSES (most to least probable):\n1. ...\n2. ...\n"
                "DIAGNOSTIC STEPS:\n"
                "  Check 1: [what to check] → If you find [X]: [action]\n"
                "  Check 2: ...\n"
                "TOOLS NEEDED: [list]\n"
                "ESCALATION TRIGGER: [when to call a specialist]\n"
                "DISCLAIMER: Always verify these steps against the official equipment "
                "manual and your site's safety procedures."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Equipment: {equipment_name}\n\n"
                f"Symptoms observed:\n{symptoms}"
            ),
        },
    ]
    return chat(token, model="general", messages=messages, max_tokens=700)


# ---------------------------------------------------------------------------
# OPS USE CASE 4 — SHIFT HANDOVER WRITER
# ---------------------------------------------------------------------------

def write_shift_handover(
    token: str,
    events: list[str],
    pending_items: list[str],
) -> str:
    """
    Write a structured shift handover report from bullet points.

    Business scenario
    ~~~~~~~~~~~~~~~~~
    At the end of a 12-hour shift, an operations engineer is tired and needs
    to hand over to the next shift.  A good handover captures: what happened,
    what is still open, what the next shift must watch, and any decisions made.
    A bad handover causes the next shift to repeat investigations, miss open
    tickets, or take actions that contradict what the previous shift decided.

    The AI takes a rough list of events and pending items and structures them
    into a clear, standardised handover report that takes 5 minutes to write
    instead of 30.

    Parameters
    ----------
    token         : Valid ops JWT token.
    events        : List of things that happened this shift (any order).
    pending_items : List of open items that need attention next shift.

    Returns
    -------
    A formatted shift handover report.
    """
    events_text   = "\n".join(f"- {e}" for e in events)
    pending_text  = "\n".join(f"- {p}" for p in pending_items)

    messages = [
        {
            "role": "system",
            "content": (
                "You are writing an operations shift handover report. "
                "It must be clear and complete so the next shift can start immediately "
                "without needing to ask questions. "
                "Format:\n"
                "SHIFT HANDOVER REPORT\n"
                "Date/Time: [leave as placeholder: __/__/__ __:__ → __:__]\n"
                "Outgoing Engineer: [leave as __________]\n"
                "Incoming Engineer: [leave as __________]\n\n"
                "SHIFT SUMMARY: [2-3 sentence overview]\n\n"
                "EVENTS THIS SHIFT:\n[numbered list with time placeholders]\n\n"
                "OPEN ITEMS FOR NEXT SHIFT:\n[numbered list, each with priority: HIGH/MEDIUM/LOW]\n\n"
                "WATCH POINTS: [things the next shift must monitor closely]\n\n"
                "DECISIONS MADE: [any decisions taken that the next shift should know about]\n\n"
                "STATUS: [NORMAL / DEGRADED / INCIDENT IN PROGRESS]"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Events this shift:\n{events_text}\n\n"
                f"Open / pending items:\n{pending_text}"
            ),
        },
    ]
    return chat(token, model="general", messages=messages, max_tokens=700)


# ---------------------------------------------------------------------------
# DEMO RUNNER
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("Enterprise vLLM Platform — Maintenance & Operations Examples")
    print("=" * 70)

    print("\n[1/5] Authenticating as operations engineer...")
    token = get_token(
        username="dave.okonkwo",
        role="ops_engineer",
        department="operations",
    )
    print(f"  Token received: {token[:40]}...")

    # -----------------------------------------------------------------------
    print("\n[2/5] Analysing production incident...")
    incident = """
    At 02:17 UTC the order processing service started returning HTTP 500 errors.
    The error logs show: "FATAL: remaining connection slots are reserved for
    non-replication superuser connections". CPU on the database server is at 95%.
    The load balancer shows 1,200 queued requests (normal is <50).
    The issue started approximately 10 minutes after a marketing email was sent
    to 500,000 customers. We did not scale the connection pool before the campaign.
    """
    rca = analyze_incident(
        token=token,
        incident_description=incident,
        system_name="Order Processing Service",
    )
    print("\n--- INCIDENT ANALYSIS ---")
    print(rca)

    # -----------------------------------------------------------------------
    print("\n[3/5] Generating runbook...")
    procedure = "PostgreSQL read replica promotion to primary"
    description = """
    When the primary fails: check if replica is in sync, stop writes to old primary,
    promote replica with pg_ctl promote, update connection strings in app config,
    restart app servers, verify writes are going to new primary, set up new replica
    from promoted server, notify team. Need to check replication lag first.
    """
    runbook = generate_runbook(
        token=token,
        procedure_name=procedure,
        steps_description=description,
    )
    print("\n--- RUNBOOK ---")
    print(runbook)

    # -----------------------------------------------------------------------
    print("\n[4/5] Equipment troubleshooting example...")
    symptoms = """
    Conveyor belt stopped mid-cycle with fault light blinking amber (3 blinks pattern).
    Before stopping there was a grinding noise from the drive pulley area.
    Belt appears slack on the return side. Motor shaft is not turning.
    Last maintenance was 6 weeks ago (belt tension adjustment).
    """
    diagnosis = troubleshoot_equipment(
        token=token,
        equipment_name="Warehouse Conveyor Belt #3 (Interroll RB5700)",
        symptoms=symptoms,
    )
    print("\n--- DIAGNOSTIC CHECKLIST ---")
    print(diagnosis)

    # -----------------------------------------------------------------------
    print("\n[5/5] Writing shift handover report...")
    events = [
        "02:17 - Production incident: order service DB connection exhaustion. Resolved at 03:45 by increasing max_connections and deploying PgBouncer.",
        "05:30 - Scheduled backup completed successfully. Backup size: 847GB.",
        "07:10 - Conveyor Belt #3 stopped with amber fault. Maintenance called, awaiting engineer.",
        "08:00 - Scheduled deployment of API v2.3.1 completed. No issues observed.",
    ]
    pending = [
        "Conveyor Belt #3 still down — maintenance engineer arriving at 09:00. Priority: HIGH.",
        "Post-incident review for DB connection exhaustion to be scheduled. Priority: HIGH.",
        "Upgrade Redis to v7.2 — scheduled for next maintenance window. Priority: MEDIUM.",
        "Review and increase connection pool limits in staging before next campaign. Priority: HIGH.",
    ]
    handover = write_shift_handover(token=token, events=events, pending_items=pending)
    print("\n--- SHIFT HANDOVER REPORT ---")
    print(handover)

    print("\n" + "=" * 70)
    print("Maintenance & Operations examples complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
