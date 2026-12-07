"""
examples/logistics_ops.py — Logistics & Supply Chain AI Assistant

WHAT THIS EXAMPLE SHOWS
------------------------
This script demonstrates how logistics and supply chain teams use the Enterprise
vLLM AI Platform to respond faster to disruptions, communicate professionally
with suppliers, and keep accurate records of exceptions and delays.

Logistics operations involve constant writing tasks under time pressure:
  - A shipment is delayed — the team must analyse the impact and decide what to do.
  - A supplier has not delivered — a firm but professional email must be sent.
  - Customs documentation is long and complex — a quick summary is needed.
  - Multiple exceptions happen in one day — an end-of-day report must be produced.

An LLM speeds up all of these because:
  - Supplier emails must be professional and consistent regardless of who writes them.
  - Impact analysis of delays follows a repeatable pattern the model has learned.
  - Customs documents contain standard fields the model can extract reliably.
  - Exception reports have a known format that the model can fill from bullet points.

RUNNING THIS EXAMPLE
--------------------
  pip install requests
  python examples/logistics_ops.py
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
            "temperature": 0.2,
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# LOGISTICS USE CASE 1 — SHIPMENT DELAY ANALYSER
# ---------------------------------------------------------------------------

def analyze_shipment_delay(
    token: str,
    shipment_id: str,
    delay_reason: str,
    impacted_items: list[str],
) -> str:
    """
    Analyse a shipment delay and return an impact assessment with suggested actions.

    Business scenario
    ~~~~~~~~~~~~~~~~~
    A container ship carrying raw materials has been held at port due to a
    customs inspection.  The logistics coordinator needs to quickly understand:
    which production lines are affected, how long they can keep running on
    existing stock, what the cost of the delay is, and what options exist
    (expedite alternative supply, hold production, substitute materials).

    The AI structures the analysis in minutes rather than the coordinator
    spending an hour pulling data together.

    Parameters
    ----------
    token          : Valid logistics JWT token.
    shipment_id    : Reference number for the shipment, e.g. "SHP-2025-00847".
    delay_reason   : What caused the delay.
    impacted_items : List of items/materials on the delayed shipment.

    Returns
    -------
    A structured delay analysis: Impact Assessment, Risk Level, Suggested
    Actions (prioritised), and Communication Recommendations.
    """
    items_text = "\n".join(f"- {item}" for item in impacted_items)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a supply chain analyst. Analyse shipment delays methodically. "
                "Structure:\n"
                "DELAY SUMMARY: [1-2 sentences]\n"
                "RISK LEVEL: [LOW / MEDIUM / HIGH / CRITICAL] with reason\n"
                "IMMEDIATE IMPACT:\n- [bullets]\n"
                "SUGGESTED ACTIONS (prioritised):\n1. [action with owner and timeline]\n2. ...\n"
                "COMMUNICATION PLAN:\n- Internal: [who needs to know]\n"
                "- External: [suppliers/customers to notify]\n"
                "COST ESTIMATE: [rough cost range if delay continues >48 hours]"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Shipment ID: {shipment_id}\n"
                f"Delay reason: {delay_reason}\n\n"
                f"Impacted items on this shipment:\n{items_text}"
            ),
        },
    ]
    return chat(token, model="general", messages=messages, max_tokens=700)


# ---------------------------------------------------------------------------
# LOGISTICS USE CASE 2 — SUPPLIER EMAIL DRAFTER
# ---------------------------------------------------------------------------

def draft_supplier_email(
    token: str,
    supplier_name: str,
    issue_description: str,
    urgency: str = "medium",
) -> str:
    """
    Draft a professional email to a supplier about a delivery or quality issue.

    Business scenario
    ~~~~~~~~~~~~~~~~~
    A supplier has delivered components that fail incoming quality inspection.
    The logistics coordinator needs to send an email that is: firm (makes the
    problem and expectations clear), professional (preserves the business
    relationship), and specific (includes the order number, the defect, and
    the required corrective action).

    Writing a good supplier email under pressure is hard — the natural
    tendency is either to be too aggressive (damaging the relationship) or too
    vague (not getting the problem fixed).  The AI produces a balanced,
    professional draft every time.

    Parameters
    ----------
    token              : Valid logistics JWT token.
    supplier_name      : The supplier's company name.
    issue_description  : What the problem is, with any reference numbers.
    urgency            : "low", "medium", "high" or "critical".

    Returns
    -------
    A complete professional email draft (Subject + Body).
    """
    urgency_tones = {
        "low":      "polite and collaborative",
        "medium":   "firm but professional",
        "high":     "direct and urgent, while remaining professional",
        "critical": "extremely direct about the business impact, formal and documented",
    }
    tone = urgency_tones.get(urgency, urgency_tones["medium"])

    messages = [
        {
            "role": "system",
            "content": (
                "You are a professional procurement and logistics manager. "
                f"Write emails that are {tone}. "
                "Format: Subject line first, then the full email body. "
                "Include: specific problem statement, impact on our operations, "
                "clear request for corrective action, response deadline, "
                "and professional close. Never be rude. Always be specific."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Supplier: {supplier_name}\n"
                f"Urgency: {urgency}\n\n"
                f"Issue: {issue_description}"
            ),
        },
    ]
    return chat(token, model="general", messages=messages, max_tokens=500)


# ---------------------------------------------------------------------------
# LOGISTICS USE CASE 3 — CUSTOMS DOCUMENT SUMMARISER
# ---------------------------------------------------------------------------

def summarize_customs_docs(token: str, document_text: str) -> str:
    """
    Extract the key information from a customs or shipping document.

    Business scenario
    ~~~~~~~~~~~~~~~~~
    A commercial invoice, packing list or certificate of origin can be 10-15
    pages of dense legal and regulatory text.  The logistics coordinator needs
    to quickly verify: what goods are declared, what country of origin is
    stated, what the declared value is, what the HS tariff codes are, and
    whether the document is complete and consistent.

    Reading and verifying a document manually takes 20-30 minutes.  The AI
    extracts the key fields in seconds.

    NOTE: AI extraction should always be verified against the original document
    before submitting to customs authorities.

    Parameters
    ----------
    token         : Valid logistics JWT token.
    document_text : The text content of the customs document.

    Returns
    -------
    A structured summary of the key customs information with any flagged
    inconsistencies or missing fields.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are a customs and trade compliance specialist. "
                "Extract and summarise the key information from customs documents. "
                "Structure:\n"
                "DOCUMENT TYPE: [Commercial Invoice / Bill of Lading / Certificate of Origin / other]\n"
                "SHIPPER: [name and country]\n"
                "CONSIGNEE: [name and country]\n"
                "GOODS DESCRIPTION: [bullets]\n"
                "HS CODES: [list if present]\n"
                "DECLARED VALUE: [with currency]\n"
                "COUNTRY OF ORIGIN: \n"
                "INCOTERMS: [if present]\n"
                "KEY DATES: [shipment date, etc.]\n"
                "FLAGS / ISSUES: [any missing fields, inconsistencies, or items needing verification]\n"
                "If a field is not present in the document, write 'Not stated'."
            ),
        },
        {
            "role": "user",
            "content": f"Summarise this customs document:\n\n{document_text}",
        },
    ]
    # Use the analysis model for long documents
    return chat(token, model="analysis", messages=messages, max_tokens=600)


# ---------------------------------------------------------------------------
# LOGISTICS USE CASE 4 — EXCEPTION REPORT GENERATOR
# ---------------------------------------------------------------------------

def generate_exception_report(token: str, exceptions: list[dict]) -> str:
    """
    Generate a formatted daily logistics exception report from a list of exceptions.

    Business scenario
    ~~~~~~~~~~~~~~~~~
    At the end of each day the logistics team submits an exception report to
    management: every delivery that was late, every quality failure, every
    stockout, and every supplier issue, with their status and resolution.

    Writing this report from memory and scratch notes takes 45-60 minutes.
    With AI, the team enters the exceptions as brief bullet points and the
    AI produces a formatted report in seconds.

    Parameters
    ----------
    token      : Valid logistics JWT token.
    exceptions : List of dicts, each with keys:
                 'type' (e.g. "Late Delivery"),
                 'reference' (order/shipment ID),
                 'description' (what happened),
                 'status' (OPEN / RESOLVED / ESCALATED).

    Returns
    -------
    A formatted exception report suitable for management review.
    """
    exceptions_text = ""
    for i, exc in enumerate(exceptions, 1):
        exceptions_text += (
            f"{i}. TYPE: {exc.get('type', 'Unknown')}\n"
            f"   REF: {exc.get('reference', 'N/A')}\n"
            f"   DESCRIPTION: {exc.get('description', '')}\n"
            f"   STATUS: {exc.get('status', 'OPEN')}\n\n"
        )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a logistics operations manager writing a daily exception report. "
                "Format the report professionally for senior management. "
                "Structure:\n"
                "DAILY LOGISTICS EXCEPTION REPORT\n"
                "Date: [__/__/____]\n"
                "Prepared by: [__________]\n\n"
                "SUMMARY: [X exceptions today: X open, X resolved, X escalated]\n\n"
                "EXCEPTIONS:\n[For each exception: numbered, with type, reference, description, "
                "current status, and recommended next action]\n\n"
                "OPEN ITEMS REQUIRING MANAGEMENT ATTENTION: [bullets]\n\n"
                "TRENDS TO NOTE: [any patterns in today's exceptions worth highlighting]"
            ),
        },
        {
            "role": "user",
            "content": f"Generate the exception report for these items:\n\n{exceptions_text}",
        },
    ]
    return chat(token, model="general", messages=messages, max_tokens=800)


# ---------------------------------------------------------------------------
# DEMO RUNNER
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("Enterprise vLLM Platform — Logistics & Supply Chain Examples")
    print("=" * 70)

    print("\n[1/5] Authenticating as logistics coordinator...")
    token = get_token(
        username="priya.sharma",
        role="logistics_coordinator",
        department="logistics",
    )
    print(f"  Token received: {token[:40]}...")

    # -----------------------------------------------------------------------
    print("\n[2/5] Analysing shipment delay...")
    delay_analysis = analyze_shipment_delay(
        token=token,
        shipment_id="SHP-2025-04821",
        delay_reason=(
            "Container held at Port of Rotterdam for random customs inspection. "
            "Expected release in 72-96 hours. This is the third delay from this "
            "port in 60 days."
        ),
        impacted_items=[
            "Electronic control units (ECUs) for Assembly Line 2 — 2 days stock remaining",
            "Hydraulic seals for maintenance backlog — 5 days stock",
            "Packaging materials — 8 days stock, non-critical",
            "Raw aluminium billets for Line 4 — 1 day stock remaining, CRITICAL",
        ],
    )
    print("\n--- DELAY ANALYSIS ---")
    print(delay_analysis)

    # -----------------------------------------------------------------------
    print("\n[3/5] Drafting supplier email...")
    email = draft_supplier_email(
        token=token,
        supplier_name="Helix Components GmbH",
        issue_description=(
            "Purchase Order PO-2025-00394 (200 units hydraulic seals, batch HYD-S-7700) "
            "delivered 14 November. Incoming QC inspection found 68 units (34%) failing "
            "pressure test at 180 bar (specification requires 220 bar minimum). "
            "These units cannot be used. We need replacement units within 5 business days "
            "to avoid production line stoppage."
        ),
        urgency="high",
    )
    print("\n--- SUPPLIER EMAIL DRAFT ---")
    print(email)

    # -----------------------------------------------------------------------
    print("\n[4/5] Summarising customs document...")
    customs_doc = """
    COMMERCIAL INVOICE
    Invoice No: INV-2025-7731
    Date: 10 November 2025

    Seller: Precision Parts Co. Ltd, 14 Industrial Avenue, Shenzhen, China
    Buyer: Acme Technologies Ltd, 100 Enterprise Way, London, UK

    Description of Goods:
    - Electronic Control Units, Model ECU-X400 — Qty: 500 pcs — Unit Price: USD 42.00 — Total: USD 21,000
    - PCB Assemblies, Rev 3.2 — Qty: 1,000 pcs — Unit Price: USD 8.50 — Total: USD 8,500

    Total Invoice Value: USD 29,500
    Currency: USD
    Incoterms: CIF London Heathrow

    Country of Origin: China
    HS Code: 8537.10 (Electronic Control Boards)

    Payment Terms: Net 60 days
    Shipment Date: 12 November 2025
    Port of Loading: Shenzhen Port
    Port of Discharge: Felixstowe, UK

    This invoice is true and correct to the best of our knowledge.
    """
    customs_summary = summarize_customs_docs(token=token, document_text=customs_doc)
    print("\n--- CUSTOMS DOCUMENT SUMMARY ---")
    print(customs_summary)

    # -----------------------------------------------------------------------
    print("\n[5/5] Generating exception report...")
    exceptions = [
        {
            "type":        "Late Delivery",
            "reference":   "SHP-2025-04821",
            "description": "Container delayed at Rotterdam customs. 72-96h delay. Critical impact on Line 4.",
            "status":      "ESCALATED",
        },
        {
            "type":        "Quality Failure",
            "reference":   "PO-2025-00394",
            "description": "34% of hydraulic seals (Helix Components) failed pressure test. Email sent to supplier.",
            "status":      "OPEN",
        },
        {
            "type":        "Stockout",
            "reference":   "SKU-ALU-BIL-4040",
            "description": "Aluminium billets at 1-day safety stock. Emergency order placed with backup supplier.",
            "status":      "RESOLVED",
        },
        {
            "type":        "Documentation Error",
            "reference":   "INV-2025-7731",
            "description": "Commercial invoice missing EORI number required for UK customs clearance.",
            "status":      "OPEN",
        },
    ]
    report = generate_exception_report(token=token, exceptions=exceptions)
    print("\n--- EXCEPTION REPORT ---")
    print(report)

    print("\n" + "=" * 70)
    print("Logistics examples complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
