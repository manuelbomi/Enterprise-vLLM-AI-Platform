"""
examples/code_review.py — Developer & Engineering AI Assistant

WHAT THIS EXAMPLE SHOWS
------------------------
This script demonstrates how software developers and engineers use the Enterprise
vLLM AI Platform to accelerate their daily coding work.

Engineers typically spend time on tasks that follow a pattern but require
careful attention: reviewing pull requests for bugs, writing documentation,
generating test cases, and explaining cryptic error messages.  An AI model
trained on billions of lines of code can do a first pass on all of these
in seconds, letting engineers focus on design and architecture decisions.

The platform routes developer requests to the "code" model — Qwen2.5-Coder-7B
— which is specifically fine-tuned on programming languages, documentation
formats, and software engineering practices.  It outperforms the general model
on code-related tasks.

TYPICAL DEVELOPER WORKFLOWS
----------------------------
1. Code review  : Paste a function or class before merging; get a list of
                  bugs, style issues and security concerns.
2. Docstrings   : Generate documentation for existing undocumented code.
3. Test cases   : Get a starting set of unit tests for a function.
4. Error triage : Paste a stack trace and get a plain-English explanation
                  of what went wrong and where to look.

RUNNING THIS EXAMPLE
--------------------
  pip install requests
  python examples/code_review.py
"""

import requests

BASE_URL = "http://localhost:8080"


# ---------------------------------------------------------------------------
# AUTHENTICATION HELPERS  (identical pattern to hr_assistant.py)
# ---------------------------------------------------------------------------

def get_token(username: str, role: str, department: str) -> str:
    """
    Authenticate with the gateway and return a JWT access token.

    Developers belong to the "engineering" department and use roles such as
    "developer", "senior_engineer" or "tech_lead".  The gateway uses the role
    to determine rate limits and which models are accessible.
    """
    response = requests.post(
        f"{BASE_URL}/v1/auth/token",
        json={"username": username, "role": role, "department": department},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()["access_token"]


def chat(token: str, model: str, messages: list[dict], max_tokens: int = 512) -> str:
    """
    Send a chat request to the platform and return the assistant's response.

    For code tasks we use model="code" (Qwen2.5-Coder-7B-Instruct).
    Temperature is set to 0 for deterministic code output — we want the
    same answer every time for the same input, not creative variations.
    """
    response = requests.post(
        f"{BASE_URL}/v1/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "model":       model,
            "messages":    messages,
            "max_tokens":  max_tokens,
            "temperature": 0,  # deterministic: ideal for code and technical output
        },
        timeout=120,  # code generation can take longer than prose
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# DEV USE CASE 1 — AUTOMATED CODE REVIEW
# ---------------------------------------------------------------------------

def review_code(token: str, code_snippet: str, language: str = "python") -> str:
    """
    Review a code snippet and return a list of issues and suggestions.

    Business scenario
    ~~~~~~~~~~~~~~~~~
    Before merging a pull request, an engineer wants a quick automated check
    for: logic bugs, security issues (SQL injection, unhandled exceptions,
    exposed secrets), performance problems, style violations, and missing
    edge-case handling.  This is not a replacement for human review — it is
    a first pass that catches obvious problems before a senior engineer
    spends time on the PR.

    Parameters
    ----------
    token        : Valid developer JWT token.
    code_snippet : The function, class or module to review.
    language     : Programming language (default "python").

    Returns
    -------
    A structured review with categories: Bugs, Security, Performance, Style,
    and Suggestions.
    """
    messages = [
        {
            "role": "system",
            "content": (
                f"You are a senior {language} engineer conducting a code review. "
                "Be thorough but constructive. Structure your review as:\n"
                "BUGS: (list any logic errors)\n"
                "SECURITY: (list any security concerns)\n"
                "PERFORMANCE: (list any performance issues)\n"
                "STYLE: (list style/readability issues)\n"
                "SUGGESTIONS: (list improvements)\n"
                "VERDICT: (APPROVE / REQUEST CHANGES with one-line reason)\n"
                "If a section has no issues write 'None found.'"
            ),
        },
        {
            "role": "user",
            "content": f"Review this {language} code:\n\n```{language}\n{code_snippet}\n```",
        },
    ]
    return chat(token, model="code", messages=messages, max_tokens=700)


# ---------------------------------------------------------------------------
# DEV USE CASE 2 — DOCSTRING GENERATOR
# ---------------------------------------------------------------------------

def generate_docstring(
    token: str,
    function_signature: str,
    function_body: str,
) -> str:
    """
    Generate a Google-style docstring for an existing function.

    Business scenario
    ~~~~~~~~~~~~~~~~~
    Legacy codebases often have thousands of functions with no documentation.
    Onboarding new engineers is slow because nobody knows what a function does
    without reading all of its code.  The AI reads the function body and
    produces a clear docstring describing: what the function does, what each
    parameter means, what it returns, and what exceptions it may raise.

    Parameters
    ----------
    token              : Valid developer JWT token.
    function_signature : The function signature line, e.g. "def process_order(order_id, user_id):"
    function_body      : The full body of the function.

    Returns
    -------
    A Google-style docstring (without the surrounding triple quotes).
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are a Python documentation expert. "
                "Write clear, concise Google-style docstrings. "
                "Include: a one-line summary, an Args section (each param with type and description), "
                "a Returns section, and a Raises section if the function raises exceptions. "
                "Return ONLY the docstring content without the surrounding triple quotes."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Write a docstring for this function:\n\n"
                f"```python\n{function_signature}\n{function_body}\n```"
            ),
        },
    ]
    return chat(token, model="code", messages=messages, max_tokens=400)


# ---------------------------------------------------------------------------
# DEV USE CASE 3 — UNIT TEST GENERATOR
# ---------------------------------------------------------------------------

def suggest_tests(token: str, function_code: str) -> str:
    """
    Generate unit test cases for a given function.

    Business scenario
    ~~~~~~~~~~~~~~~~~
    Test coverage is often low because writing tests is time-consuming.
    Engineers know they should test edge cases but under deadline pressure
    they skip them.  The AI reads the function and proposes test cases
    covering: the happy path, boundary conditions, error/exception cases,
    and type edge cases.  Engineers review the suggestions and add the
    ones that make sense.

    Parameters
    ----------
    token         : Valid developer JWT token.
    function_code : The complete function to generate tests for.

    Returns
    -------
    A set of pytest test functions as a Python code string.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are a Python testing expert using pytest. "
                "Write thorough unit tests covering: happy path, boundary conditions, "
                "empty/None inputs, error conditions, and type errors. "
                "Use clear test names (test_<function>_<scenario>). "
                "Include a brief comment on each test explaining what it covers. "
                "Return only valid Python code."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Write pytest unit tests for this function:\n\n"
                f"```python\n{function_code}\n```"
            ),
        },
    ]
    return chat(token, model="code", messages=messages, max_tokens=800)


# ---------------------------------------------------------------------------
# DEV USE CASE 4 — ERROR EXPLAINER
# ---------------------------------------------------------------------------

def explain_error(token: str, error_message: str, stack_trace: str) -> str:
    """
    Explain a Python error in plain English and suggest how to fix it.

    Business scenario
    ~~~~~~~~~~~~~~~~~
    Junior engineers often waste 30-60 minutes on errors that an experienced
    engineer would fix in 5 minutes.  Pasting the error into the AI gives an
    immediate plain-language explanation: what the error means, why it happens,
    what line to look at, and what the most common fixes are.  This is
    especially useful for cryptic errors like memory errors, threading bugs
    or framework-specific exceptions.

    Parameters
    ----------
    token         : Valid developer JWT token.
    error_message : The error type and message string.
    stack_trace   : The full stack trace (or as much as is available).

    Returns
    -------
    A plain-English explanation with: what the error means, the most likely
    cause based on the stack trace, and step-by-step fix suggestions.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are a senior Python engineer helping a junior colleague. "
                "Explain errors clearly and kindly. Structure your answer as:\n"
                "WHAT THIS ERROR MEANS: (plain English explanation)\n"
                "MOST LIKELY CAUSE: (based on the stack trace)\n"
                "HOW TO FIX IT:\n1. [step]\n2. [step]\n...\n"
                "PREVENTION TIP: (how to avoid this in future)"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Error: {error_message}\n\n"
                f"Stack trace:\n{stack_trace}"
            ),
        },
    ]
    return chat(token, model="code", messages=messages, max_tokens=500)


# ---------------------------------------------------------------------------
# DEMO RUNNER
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("Enterprise vLLM Platform — Developer Examples")
    print("=" * 70)

    print("\n[1/5] Authenticating as senior developer...")
    token = get_token(
        username="raj.patel",
        role="senior_engineer",
        department="engineering",
    )
    print(f"  Token received: {token[:40]}...")

    # -----------------------------------------------------------------------
    print("\n[2/5] Code review example...")
    buggy_code = """
def calculate_discount(price, discount_percent, user_type):
    if user_type == 'vip':
        discount_percent = discount_percent + 10
    discounted = price - (price * discount_percent / 100)
    conn = db.connect(password='hardcoded_password_123')
    conn.execute(f"UPDATE orders SET price = {discounted} WHERE user = '{user_type}'")
    return discounted
"""
    review = review_code(token=token, code_snippet=buggy_code, language="python")
    print("\n--- CODE REVIEW ---")
    print(review)

    # -----------------------------------------------------------------------
    print("\n[3/5] Docstring generation example...")
    signature = "def retry_with_backoff(func, max_attempts=3, base_delay=1.0, exceptions=(Exception,)):"
    body = """
    attempt = 0
    while attempt < max_attempts:
        try:
            return func()
        except exceptions as e:
            attempt += 1
            if attempt == max_attempts:
                raise
            time.sleep(base_delay * (2 ** attempt))
"""
    docstring = generate_docstring(token=token, function_signature=signature, function_body=body)
    print("\n--- GENERATED DOCSTRING ---")
    print('"""')
    print(docstring)
    print('"""')

    # -----------------------------------------------------------------------
    print("\n[4/5] Unit test generation example...")
    function_to_test = """
def parse_config(config_str: str) -> dict:
    if not config_str or not config_str.strip():
        return {}
    pairs = config_str.strip().split(',')
    result = {}
    for pair in pairs:
        key, _, value = pair.partition('=')
        if not key.strip():
            raise ValueError(f"Empty key in config pair: {pair!r}")
        result[key.strip()] = value.strip()
    return result
"""
    tests = suggest_tests(token=token, function_code=function_to_test)
    print("\n--- SUGGESTED UNIT TESTS ---")
    print(tests)

    # -----------------------------------------------------------------------
    print("\n[5/5] Error explanation example...")
    error_msg = "RecursionError: maximum recursion depth exceeded in comparison"
    stack = """
  File "app/services/category_service.py", line 47, in get_children
    children = [get_children(child_id) for child_id in row['children']]
  File "app/services/category_service.py", line 47, in get_children
    children = [get_children(child_id) for child_id in row['children']]
  ... (repeats 996 more times)
  File "app/services/category_service.py", line 44, in get_children
    row = db.query('SELECT * FROM categories WHERE id = ?', [cat_id])
"""
    explanation = explain_error(token=token, error_message=error_msg, stack_trace=stack)
    print("\n--- ERROR EXPLANATION ---")
    print(explanation)

    print("\n" + "=" * 70)
    print("Developer examples complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
