"""
examples/hr_assistant.py — HR Department AI Assistant

WHAT THIS EXAMPLE SHOWS
------------------------
This script demonstrates how the Human Resources (HR) department connects to
the Enterprise vLLM AI Platform and uses it to speed up repetitive writing tasks.

HR teams spend a large part of their week drafting the same types of documents
over and over: job descriptions, company policies, interview question sets,
performance review summaries. These documents follow predictable structures but
take hours to write from scratch.

A large language model is very good at this kind of structured writing because:
  - It has seen millions of similar documents during pre-training.
  - It can apply a consistent tone and format every time.
  - It frees HR professionals to focus on decisions, not drafting.

HOW THE PLATFORM WORKS FROM HR'S PERSPECTIVE
---------------------------------------------
1. HR staff log in through the gateway and receive a short-lived JWT token.
2. Every AI request carries that token so the platform knows who is asking,
   what department they belong to, and what models they are allowed to use.
3. The gateway forwards the request to LiteLLM, which routes it to the right
   vLLM model backend.
4. Every request is logged in the audit trail — required for compliance audits.

RUNNING THIS EXAMPLE
--------------------
Make sure the platform is running (see README), then:
  pip install requests
  python examples/hr_assistant.py
"""

import json
import requests

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

# The gateway is the single entry point for all AI requests.
# In production this would be your internal DNS name or load balancer address.
BASE_URL = "http://localhost:8080"


# ---------------------------------------------------------------------------
# AUTHENTICATION HELPERS
# ---------------------------------------------------------------------------

def get_token(username: str, role: str, department: str) -> str:
    """
    Log in to the platform and return a JWT access token.

    The token encodes the user's role and department.  The gateway uses these
    to decide:
      - Which AI models this user may call.
      - What rate limits apply (HR gets fewer tokens/minute than a developer).
      - Which rows appear in that user's audit log view.

    Parameters
    ----------
    username   : The employee's username (e.g. "alice.jones").
    role       : The employee's role (e.g. "hr_manager", "hr_staff").
    department : The employee's department (e.g. "hr").

    Returns
    -------
    A JWT string to pass as a Bearer token in subsequent requests.
    """
    response = requests.post(
        f"{BASE_URL}/v1/auth/token",
        json={
            "username":   username,
            "role":       role,       # determines model access and rate limits
            "department": department, # recorded in every audit log entry
        },
        timeout=10,
    )
    response.raise_for_status()
    return response.json()["access_token"]


def chat(token: str, model: str, messages: list[dict], max_tokens: int = 512) -> str:
    """
    Send a conversation to the AI platform and return the assistant's reply.

    This is an OpenAI-compatible chat completion call.  The gateway accepts
    the same message format as the OpenAI API, so existing OpenAI SDK code
    can point at this gateway with minimal changes.

    Parameters
    ----------
    token      : JWT access token from get_token().
    model      : Which model to use. HR typically uses "general" (Qwen 7B).
                 Available models: general, code, fast, analysis.
    messages   : List of dicts with "role" ("system"/"user"/"assistant")
                 and "content" (the text).
    max_tokens : Maximum number of tokens in the reply.
                 Keep this low for simple outputs, higher for long documents.

    Returns
    -------
    The assistant's reply as a plain string.
    """
    response = requests.post(
        f"{BASE_URL}/v1/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "model":      model,
            "messages":   messages,
            "max_tokens": max_tokens,
            "temperature": 0.3,  # low temperature = consistent, professional tone
        },
        timeout=60,  # LLM responses can take a few seconds; don't time out early
    )
    response.raise_for_status()
    # The response follows OpenAI's format: choices[0].message.content
    return response.json()["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# HR USE CASE 1 — JOB DESCRIPTION GENERATOR
# ---------------------------------------------------------------------------

def generate_job_description(
    token: str,
    job_title: str,
    department: str,
    requirements: list[str],
) -> str:
    """
    Generate a complete job description for an open role.

    Business scenario
    ~~~~~~~~~~~~~~~~~
    When a manager opens a new headcount request, HR must write a job
    description before the role can be posted on LinkedIn or the careers page.
    Writing from scratch takes 30-60 minutes per role.  With AI, the first
    draft is ready in seconds and HR edits rather than writes.

    Parameters
    ----------
    token        : Valid HR JWT token.
    job_title    : e.g. "Senior Data Engineer"
    department   : e.g. "Engineering"
    requirements : A list of key skills/experience required for the role.

    Returns
    -------
    A multi-paragraph job description ready for review and posting.
    """
    # Build a clear, specific prompt.  The more context we give the model,
    # the more accurate and company-relevant the output will be.
    requirements_text = "\n".join(f"- {r}" for r in requirements)
    messages = [
        {
            "role": "system",
            "content": (
                "You are an experienced HR writer at a large technology company. "
                "Write clear, inclusive and professional job descriptions. "
                "Use plain English. Avoid jargon. Include: job summary, "
                "key responsibilities (bullet list), required qualifications "
                "(bullet list), preferred qualifications (bullet list), "
                "and a short paragraph about the company culture and benefits."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Write a job description for the role: {job_title}\n"
                f"Department: {department}\n"
                f"Key requirements:\n{requirements_text}"
            ),
        },
    ]
    return chat(token, model="general", messages=messages, max_tokens=800)


# ---------------------------------------------------------------------------
# HR USE CASE 2 — POLICY DOCUMENT DRAFTER
# ---------------------------------------------------------------------------

def draft_policy(token: str, policy_topic: str, company_name: str) -> str:
    """
    Draft an HR policy document on a given topic.

    Business scenario
    ~~~~~~~~~~~~~~~~~
    HR regularly needs to create or update policies: remote work, expense
    reimbursement, code of conduct, data privacy.  A policy document must
    be clear, consistent and legally defensible.  The AI produces a solid
    first draft that the legal and HR teams can review and approve — cutting
    drafting time from days to hours.

    Parameters
    ----------
    token          : Valid HR JWT token.
    policy_topic   : e.g. "Remote Work and Flexible Hours Policy"
    company_name   : e.g. "Acme Corporation"

    Returns
    -------
    A structured policy document with purpose, scope, definitions,
    policy details, responsibilities and effective date placeholder.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are a professional HR policy writer. "
                "Write formal but readable HR policies. "
                "Structure: 1. Purpose, 2. Scope, 3. Definitions, "
                "4. Policy Details (numbered sections), 5. Responsibilities, "
                "6. Effective Date (leave as [DATE]). "
                "Be specific and actionable."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Draft a company HR policy for: {policy_topic}\n"
                f"Company name: {company_name}"
            ),
        },
    ]
    return chat(token, model="general", messages=messages, max_tokens=900)


# ---------------------------------------------------------------------------
# HR USE CASE 3 — INTERVIEW QUESTION GENERATOR
# ---------------------------------------------------------------------------

def create_interview_questions(
    token: str,
    role: str,
    num_questions: int = 5,
) -> list[str]:
    """
    Generate structured interview questions for a specific role.

    Business scenario
    ~~~~~~~~~~~~~~~~~
    Interviewers often reuse the same generic questions.  Tailored questions
    reveal whether a candidate has the specific competencies a role needs.
    The AI generates a mix of behavioural questions (past experience),
    situational questions (hypothetical scenarios), and technical questions
    appropriate for the role.

    Parameters
    ----------
    token         : Valid HR JWT token.
    role          : e.g. "Supply Chain Manager"
    num_questions : How many questions to generate (default 5).

    Returns
    -------
    A list of question strings.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert interviewer. Generate structured interview questions "
                "that reveal competency, problem-solving ability and cultural fit. "
                "Mix behavioural questions (starting with 'Tell me about a time...'), "
                "situational questions ('How would you handle...') and role-specific "
                "technical questions. Return ONLY a JSON array of question strings, "
                "no extra text."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Generate {num_questions} interview questions for the role: {role}. "
                "Return a JSON array."
            ),
        },
    ]
    raw = chat(token, model="general", messages=messages, max_tokens=600)
    # The model returns a JSON array.  Parse it safely.
    try:
        questions = json.loads(raw)
        if isinstance(questions, list):
            return questions
    except (json.JSONDecodeError, ValueError):
        pass
    # Fallback: split on newlines if JSON parsing fails
    return [line.strip("- •").strip() for line in raw.splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# HR USE CASE 4 — PERFORMANCE REVIEW SUMMARISER
# ---------------------------------------------------------------------------

def summarize_performance_review(token: str, review_text: str) -> str:
    """
    Summarise a long performance review into a structured, actionable summary.

    Business scenario
    ~~~~~~~~~~~~~~~~~
    Performance reviews are often long and unstructured — a manager may write
    three pages of narrative notes.  HR needs a consistent one-page summary
    that highlights: overall performance rating, key strengths, areas for
    improvement, and agreed development actions.  The AI reads the full review
    and produces a standard-format summary in seconds.

    Parameters
    ----------
    token       : Valid HR JWT token.
    review_text : The full text of the performance review.

    Returns
    -------
    A structured summary with sections for Strengths, Areas for Improvement,
    Development Actions, and an Overall Assessment.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are an HR performance management specialist. "
                "Summarise performance reviews into a consistent structured format. "
                "Output format:\n"
                "OVERALL ASSESSMENT: [1-2 sentences]\n"
                "KEY STRENGTHS:\n- [bullet points]\n"
                "AREAS FOR IMPROVEMENT:\n- [bullet points]\n"
                "DEVELOPMENT ACTIONS:\n- [bullet points]\n"
                "Be objective and constructive. Do not add information not in the review."
            ),
        },
        {
            "role": "user",
            "content": f"Summarise this performance review:\n\n{review_text}",
        },
    ]
    return chat(token, model="general", messages=messages, max_tokens=500)


# ---------------------------------------------------------------------------
# DEMO RUNNER
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("Enterprise vLLM Platform — HR Department Examples")
    print("=" * 70)

    # Step 1: Authenticate as an HR manager.
    # In a real system the user would log in through the web UI or SSO.
    print("\n[1/5] Authenticating as HR manager...")
    token = get_token(
        username="sarah.chen",
        role="hr_manager",
        department="hr",
    )
    print(f"  Token received (first 40 chars): {token[:40]}...")

    # -----------------------------------------------------------------------
    print("\n[2/5] Generating job description...")
    jd = generate_job_description(
        token=token,
        job_title="Senior Data Engineer",
        department="Engineering",
        requirements=[
            "5+ years of experience with Python and SQL",
            "Experience with cloud data platforms (Snowflake, BigQuery or Redshift)",
            "Strong understanding of data modelling and pipeline design",
            "Experience with dbt, Airflow or similar orchestration tools",
            "Excellent communication skills and ability to work with non-technical stakeholders",
        ],
    )
    print("\n--- JOB DESCRIPTION ---")
    print(jd)

    # -----------------------------------------------------------------------
    print("\n[3/5] Drafting Remote Work Policy...")
    policy = draft_policy(
        token=token,
        policy_topic="Hybrid and Remote Work Policy",
        company_name="Acme Technologies Ltd",
    )
    print("\n--- POLICY DRAFT ---")
    print(policy)

    # -----------------------------------------------------------------------
    print("\n[4/5] Generating interview questions...")
    questions = create_interview_questions(
        token=token,
        role="Supply Chain Manager",
        num_questions=6,
    )
    print("\n--- INTERVIEW QUESTIONS ---")
    for i, q in enumerate(questions, 1):
        print(f"  {i}. {q}")

    # -----------------------------------------------------------------------
    print("\n[5/5] Summarising performance review...")
    sample_review = """
    Over the past 12 months, James has consistently delivered high-quality work on the
    inventory management system project. He took ownership of the database migration in
    Q2 and completed it two weeks ahead of schedule with zero production incidents.
    His technical skills in Python and SQL are excellent, and he proactively helped
    two junior team members improve their code quality through informal code reviews.

    Areas where James needs to grow: he sometimes struggles to communicate blockers
    early enough, which caused a two-day delay on the reporting module in Q3.
    He has also shown some reluctance to engage with the product team directly,
    preferring to route all communication through his line manager.

    Development goals agreed for next year: take ownership of at least one
    cross-functional project, complete the internal leadership development course,
    and present at one internal engineering all-hands.
    """
    summary = summarize_performance_review(token=token, review_text=sample_review)
    print("\n--- PERFORMANCE REVIEW SUMMARY ---")
    print(summary)

    print("\n" + "=" * 70)
    print("HR examples complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
