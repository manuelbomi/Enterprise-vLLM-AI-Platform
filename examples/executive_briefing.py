"""
examples/executive_briefing.py — Executive (CEO / CTO) AI Assistant

WHAT THIS EXAMPLE SHOWS
------------------------
This script demonstrates how senior executives use the Enterprise vLLM AI
Platform to stay on top of large volumes of information and communicate
complex ideas more clearly.

Executives face a specific challenge: they need to make fast, well-informed
decisions across many domains simultaneously, but they cannot read every
technical report, attend every meeting, or understand every engineering concept
in depth.  AI bridges that gap.

HOW EXECUTIVES USE THIS PLATFORM
----------------------------------
1. Technical report summarisation
   An engineer writes a 20-page architecture review.  The CTO needs the key
   points in 5 minutes before a board call.  The AI reads the full report and
   returns a crisp executive summary.

2. Board update generation
   The CEO receives weekly metrics from Finance, Sales and Engineering.
   Instead of spending an hour writing the board update email, they describe
   the numbers and highlights and the AI drafts the email.

3. Technical-to-business translation
   The engineering team explains why the API migration will take 3 months.
   The CEO needs to explain this to investors without technical jargon.
   The AI translates the technical explanation into plain business language.

4. Competitive analysis summary
   The strategy team has pulled together a large dataset of competitor
   product features and pricing.  The AI distills this into a structured
   analysis the leadership team can discuss.

MODEL SELECTION
---------------
- Long documents (reports, competitor data): model="analysis" (Mistral-7B,
  larger context window, better at long-form reasoning)
- Short tasks (email drafts, translations): model="general" (Qwen-7B, faster)

RUNNING THIS EXAMPLE
--------------------
  pip install requests
  python examples/executive_briefing.py
"""

import requests

BASE_URL = "http://localhost:8080"


# ---------------------------------------------------------------------------
# AUTHENTICATION HELPERS
# ---------------------------------------------------------------------------

def get_token(username: str, role: str, department: str) -> str:
    """Authenticate and return a JWT token for the platform."""
    response = requests.post(
        f"{BASE_URL}/v1/auth/token",
        json={"username": username, "role": role, "department": department},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()["access_token"]


def chat(token: str, model: str, messages: list[dict], max_tokens: int = 600) -> str:
    """Send a chat request and return the assistant's reply."""
    response = requests.post(
        f"{BASE_URL}/v1/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "model":       model,
            "messages":    messages,
            "max_tokens":  max_tokens,
            "temperature": 0.2,  # slightly creative for drafting, but stays on-topic
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# EXEC USE CASE 1 — TECHNICAL REPORT SUMMARISER
# ---------------------------------------------------------------------------

def summarize_technical_report(
    token: str,
    report_text: str,
    audience: str = "executive",
) -> str:
    """
    Condense a long technical report into a short executive summary.

    Business scenario
    ~~~~~~~~~~~~~~~~~
    A CTO receives a detailed infrastructure capacity planning report from
    the platform engineering team.  It is 15 pages long and full of graphs,
    benchmark numbers and technical terminology.  Before the board call in
    30 minutes, the CTO needs: the main finding, the recommended action, the
    cost implication, and the timeline.  The AI extracts exactly that.

    Parameters
    ----------
    token       : Valid executive JWT token.
    report_text : The full text of the report to summarise.
    audience    : Who will read the summary ("executive", "board", "technical").

    Returns
    -------
    A structured summary with: Main Finding, Recommended Action,
    Cost Implication, Timeline, and Key Risks.
    """
    audience_instructions = {
        "executive": "Write for a CTO or VP who understands technology but needs high-level clarity.",
        "board":     "Write for a board of directors with business backgrounds. Avoid all technical jargon.",
        "technical": "Write for a senior engineer. Keep technical accuracy.",
    }
    guidance = audience_instructions.get(audience, audience_instructions["executive"])

    messages = [
        {
            "role": "system",
            "content": (
                f"You are an expert technical writer and strategist. {guidance}\n"
                "Summarise technical reports into this format:\n"
                "MAIN FINDING: [1-2 sentences]\n"
                "RECOMMENDED ACTION: [1-2 sentences]\n"
                "COST IMPLICATION: [1-2 sentences]\n"
                "TIMELINE: [1 sentence]\n"
                "KEY RISKS: [2-3 bullet points]\n"
                "Be concise. Use numbers where they appear in the report."
            ),
        },
        {
            "role": "user",
            "content": f"Summarise this technical report:\n\n{report_text}",
        },
    ]
    # Use "analysis" model for long documents — it handles larger context better
    return chat(token, model="analysis", messages=messages, max_tokens=500)


# ---------------------------------------------------------------------------
# EXEC USE CASE 2 — BOARD UPDATE GENERATOR
# ---------------------------------------------------------------------------

def generate_board_update(
    token: str,
    metrics: dict,
    highlights: list[str],
) -> str:
    """
    Generate a concise board update email from raw metrics and bullet points.

    Business scenario
    ~~~~~~~~~~~~~~~~~
    Every Monday the CEO spends 45 minutes writing the weekly board update
    email.  With AI, they describe the numbers and key events, and the AI
    drafts the full email in a professional, board-appropriate tone.
    The CEO spends 5 minutes editing instead of 45 minutes writing.

    Parameters
    ----------
    token      : Valid executive JWT token.
    metrics    : A dict of key metrics, e.g.:
                 {"revenue_mtd": "$4.2M", "new_customers": 38, "churn": "2.1%"}
    highlights : A list of notable events this week.

    Returns
    -------
    A professional board update email (ready to send after review).
    """
    metrics_text = "\n".join(f"- {k}: {v}" for k, v in metrics.items())
    highlights_text = "\n".join(f"- {h}" for h in highlights)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a Chief of Staff writing a weekly board update email. "
                "Tone: professional, confident, concise. "
                "Structure: opening paragraph (overall state of the business), "
                "Metrics section (table or bullets), Highlights section, "
                "Challenges section (honest about issues), "
                "Next week priorities. "
                "End with a one-line forward-looking close."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Write the weekly board update email.\n\n"
                f"Key Metrics:\n{metrics_text}\n\n"
                f"This Week's Highlights:\n{highlights_text}"
            ),
        },
    ]
    return chat(token, model="general", messages=messages, max_tokens=700)


# ---------------------------------------------------------------------------
# EXEC USE CASE 3 — TECHNICAL-TO-BUSINESS TRANSLATOR
# ---------------------------------------------------------------------------

def translate_technical_to_business(
    token: str,
    technical_explanation: str,
) -> str:
    """
    Rewrite a technical explanation in plain business language.

    Business scenario
    ~~~~~~~~~~~~~~~~~
    The engineering team explains why a database migration is needed.
    The explanation involves terms like "schema drift", "index fragmentation",
    "read replica lag" and "connection pool exhaustion".
    The CEO needs to explain the situation to investors using language that
    non-technical people can understand — without losing the substance.

    Parameters
    ----------
    token                  : Valid executive JWT token.
    technical_explanation  : The technical explanation to translate.

    Returns
    -------
    A plain-English version suitable for a business audience.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are a technology translator who helps executives explain "
                "technical concepts to business audiences. "
                "Rules: NO technical jargon. Use analogies where helpful. "
                "Keep the same meaning and level of urgency. "
                "Maximum 150 words. "
                "Start directly with the explanation — no preamble."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Translate this technical explanation into plain business language:\n\n"
                f"{technical_explanation}"
            ),
        },
    ]
    return chat(token, model="general", messages=messages, max_tokens=300)


# ---------------------------------------------------------------------------
# EXEC USE CASE 4 — COMPETITIVE ANALYSIS SUMMARY
# ---------------------------------------------------------------------------

def competitive_analysis_summary(token: str, competitor_data: str) -> str:
    """
    Summarise competitive intelligence data into a structured analysis.

    Business scenario
    ~~~~~~~~~~~~~~~~~
    The strategy team has gathered information about three key competitors:
    their pricing changes, new product features, job postings (a signal of
    investment areas), and customer reviews.  The leadership team has a
    strategy offsite in two days.  The AI takes the raw data and produces
    a structured two-page competitive landscape summary.

    Parameters
    ----------
    token           : Valid executive JWT token.
    competitor_data : Raw text containing competitor intelligence.

    Returns
    -------
    A structured competitive analysis with sections for each competitor
    and an overall strategic implications section.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strategy consultant. Analyse competitor data and produce "
                "a clear competitive landscape summary. Structure:\n"
                "COMPETITIVE LANDSCAPE OVERVIEW: (2 sentences)\n"
                "For each competitor:\n"
                "  COMPETITOR NAME:\n"
                "  Strengths: (bullets)\n"
                "  Weaknesses: (bullets)\n"
                "  Recent moves: (bullets)\n"
                "STRATEGIC IMPLICATIONS FOR US: (3-5 bullet points)\n"
                "RECOMMENDED RESPONSES: (numbered list)\n"
                "Be direct and opinionated — executives want recommendations, not just descriptions."
            ),
        },
        {
            "role": "user",
            "content": f"Analyse this competitive intelligence data:\n\n{competitor_data}",
        },
    ]
    # Long competitor data needs the analysis model's larger context window
    return chat(token, model="analysis", messages=messages, max_tokens=900)


# ---------------------------------------------------------------------------
# DEMO RUNNER
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("Enterprise vLLM Platform — Executive Examples")
    print("=" * 70)

    print("\n[1/5] Authenticating as CTO...")
    token = get_token(
        username="marcus.okafor",
        role="cto",
        department="executive",
    )
    print(f"  Token received: {token[:40]}...")

    # -----------------------------------------------------------------------
    print("\n[2/5] Summarising technical report (infrastructure capacity)...")
    report = """
    Infrastructure Capacity Planning Report — Q4 2025
    Platform Engineering Team

    Current State: Our primary PostgreSQL cluster is running at 78% CPU utilization
    during peak hours (09:00-11:00 and 14:00-16:00 UTC). Read replica lag has
    increased from an average of 120ms in Q2 to 890ms in Q4, causing intermittent
    timeout errors on the reporting dashboard. The API gateway's connection pool
    is exhausted 12% of the time during peak, resulting in HTTP 503 errors.

    Root Cause: User growth of 340% over 12 months has outpaced infrastructure scaling.
    The current 8-core / 64GB primary database server was sized for 50,000 MAU;
    we now have 220,000 MAU.

    Recommendation: Upgrade primary database to 32-core / 256GB (AWS db.r6g.8xlarge)
    and add two additional read replicas. Estimated cost increase: $4,200/month.
    This will reduce peak CPU to approximately 35% and eliminate connection pool
    exhaustion. Migration downtime: 4 hours, recommended for a Saturday night.

    Timeline: 3 weeks to procure, configure, test and migrate.

    Risks: 1) Migration window may need to extend if data volume grows faster than
    projected. 2) Application code must be updated to use connection pooling (PgBouncer)
    or the new instance will hit the same limits within 6 months.
    """
    summary = summarize_technical_report(token=token, report_text=report, audience="board")
    print("\n--- EXECUTIVE SUMMARY ---")
    print(summary)

    # -----------------------------------------------------------------------
    print("\n[3/5] Generating board update email...")
    metrics = {
        "Revenue (MTD)":        "$5.1M (+18% vs last month)",
        "New Customers":         "142 (+12% vs last month)",
        "Churn Rate":            "1.8% (down from 2.3%)",
        "NPS Score":             "61 (up from 54)",
        "Platform Uptime":       "99.7%",
        "Support Tickets":       "1,240 (-8% vs last month)",
    }
    highlights = [
        "Signed enterprise contract with Meridian Logistics (ARR: $480K)",
        "Launched new analytics dashboard — 68% of active users enabled it in first week",
        "Completed Q3 SOC 2 Type II audit with zero critical findings",
        "Engineering headcount reached 48 — all Q4 roles filled",
    ]
    board_update = generate_board_update(token=token, metrics=metrics, highlights=highlights)
    print("\n--- BOARD UPDATE EMAIL ---")
    print(board_update)

    # -----------------------------------------------------------------------
    print("\n[4/5] Translating technical explanation to business language...")
    tech_explanation = """
    We need to perform a database schema migration because our current schema uses
    a single-table inheritance pattern for order states, which creates B-tree index
    fragmentation at our current write volume (approximately 40,000 order state
    transitions per hour). The index bloat has grown to 340% of the base table size,
    causing sequential scan fallbacks that account for the P95 latency regression
    we observed (from 85ms to 420ms) on the order status API endpoint.
    """
    business_version = translate_technical_to_business(
        token=token,
        technical_explanation=tech_explanation,
    )
    print("\n--- BUSINESS VERSION ---")
    print(business_version)

    # -----------------------------------------------------------------------
    print("\n[5/5] Generating competitive analysis summary...")
    competitor_data = """
    COMPETITOR A — CloudFlow Analytics:
    - Raised $45M Series C in October. 150 new job postings (ML Engineers, Enterprise Sales).
    - Launched real-time streaming analytics product in Q3. Customer reviews mention
      poor documentation but powerful API. Pricing increased 25% for enterprise tier.

    COMPETITOR B — DataPulse Inc:
    - Acquired by GlobalTech for $380M in September. Integration underway.
    - Product development appears to have slowed since acquisition announcement.
    - Two key engineers left to join startups. Customer reviews mention increased
      support response times.

    COMPETITOR C — Nexus Data:
    - Bootstrapped, strong in mid-market. No funding news.
    - Launched a no-code version in Q4. Very positive reviews from non-technical buyers.
    - Pricing is 40% lower than ours for entry-tier plans.
    """
    analysis = competitive_analysis_summary(token=token, competitor_data=competitor_data)
    print("\n--- COMPETITIVE ANALYSIS ---")
    print(analysis)

    print("\n" + "=" * 70)
    print("Executive examples complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
