"""Deterministic CV checks. No LLM calls, so they are free, fast and repeatable.

Each check tests one thing and returns a CheckResult with the evidence behind it,
so a failure says what to fix. A "gate" must pass before a CV can be used.
A "score" is for comparing two versions of the agent.
"""

import re
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Literal, Optional

import yaml
from markdown import markdown
from pydantic import BaseModel, Field

from agent.models import OptimizedCV

TECH_TERMS_PATH = Path(__file__).resolve().parent.parent / "data" / "tech_terms.yaml"
YOE_TOLERANCE = 2
MAX_BULLETS_PER_ROLE = 4
MAX_BULLETS = 14
MAX_WORDS = 700
MAX_BULLET_WORDS = 40

# Claims that change how impressive a project sounds. Each needs support in the
# master CV records of the same employer.
RISKY_CLAIMS = {
    "real-time": r"real[\s-]?time",
    "low latency": r"low[\s-]latency",
    "streaming": r"\bstreaming\b",
    "large scale": r"(?:large|massive)[\s-]scale|\bat scale\b",
    "company-wide": r"company[\s-]?wide|organi[sz]ation[\s-]wide",
    "global": r"\bglobal(?:ly)?\b",
    "state of the art": r"state[\s-]of[\s-]the[\s-]art|cutting[\s-]edge|world[\s-]class",
    "people management": r"\b(?:managed|mentored|hired|line[\s-]managed)\b[^.]{0,40}\b(?:team|engineers?|scientists?|analysts?|juniors?|people)\b",
}


class CheckResult(BaseModel):
    name: str
    kind: Literal["gate", "score"]
    status: Literal["pass", "fail", "error"]
    score: Optional[float] = Field(default=None, description="0-100, for scores only")
    evidence: List[str] = Field(default_factory=list)


def _gate(name: str, problems: List[str]) -> CheckResult:
    return CheckResult(name=name, kind="gate", status="fail" if problems else "pass", evidence=problems)


def _norm(text) -> str:
    text = str(text).lower().replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", text).strip()


def _dump(data) -> str:
    return yaml.safe_dump(data, default_flow_style=False, allow_unicode=True, width=10_000)


# --- Master CV lookups -------------------------------------------------------

def _same_company(a: str, b: str) -> bool:
    a, b = _norm(a), _norm(b)
    return bool(a and b) and (a in b or b in a)


def employer_records(master: dict, company: str) -> str:
    """Everything the master CV says about one employer. Projects with no company
    are included for every employer; master_data_problems reports them."""
    roles = [r for r in master["work_experience"] if _same_company(r["company"], company)]
    projects = [
        p for p in master.get("selected_projects", [])
        if not p.get("company") or _same_company(p["company"], company)
    ]
    return _dump(roles) + _dump(projects)


def master_data_problems(master: dict) -> List[str]:
    """Gaps in the master CV that force the agent to guess."""
    problems = []
    projects = master.get("selected_projects", [])
    for project in projects:
        for field in ("company", "tools"):
            if not project.get(field):
                problems.append(f"Project '{project['name']}' has no {field}")
    for role in master["work_experience"]:
        if not any(_same_company(p.get("company", ""), role["company"]) for p in projects):
            problems.append(f"No project for {role['title']}, {role['company']} ({role['dates']})")
    return problems


def _role_text(exp) -> str:
    """Only what a reader sees. technical_stack is not rendered, so it is left out."""
    return ". ".join([exp.role_summary, *(exp.project_highlight or [])])


# --- Terms -------------------------------------------------------------------

@lru_cache
def _tech_patterns() -> Dict[str, re.Pattern]:
    with open(TECH_TERMS_PATH) as f:
        terms = yaml.safe_load(f)
    patterns = {}
    for name, spellings in terms.items():
        parts = [
            s[3:] if s.startswith("re:") else rf"(?i:(?<!\w){re.escape(s)}(?!\w))"
            for s in spellings
        ]
        patterns[name] = re.compile("|".join(parts), re.MULTILINE)
    return patterns


def find_terms(text: str) -> set:
    return {name for name, pattern in _tech_patterns().items() if pattern.search(text)}


def master_terms(master: dict) -> set:
    # One list item per line, so that single-letter names such as R are recognised.
    return find_terms(_dump(master))


# --- Numbers -----------------------------------------------------------------

_UNITS = {
    "%": "%", "percent": "%", "x": "x", "times": "x",
    "second": "second", "sec": "second", "minute": "minute", "min": "minute",
    "hour": "hour", "hr": "hour", "day": "day", "week": "week", "month": "month",
}
_MAGNITUDE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "billion": 1e9}
_NUMBER = re.compile(
    r"(?<![\w.])\$?(\d[\d,]*(?:\.\d+)?)\s*(?:(k|m|b|thousand|million|billion)\b)?\+?\s*-?"
    r"(%|percent\b|x\b|times\b|(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?)\b)?",
    re.IGNORECASE,
)
_WORD_NUMBERS = [
    (r"\bdoubl(?:e|ed|es|ing)\b|\btwofold\b", (2.0, "x")),
    (r"\btripl(?:e|ed|es|ing)\b|\bthreefold\b", (3.0, "x")),
    (r"\bhalv(?:e|ed|es|ing)\b", (50.0, "%")),
    (r"\bdozen\b", (12.0, "")),
]


def extract_numbers(text: str) -> Dict[tuple, str]:
    """Numbers as (value, unit) -> the words they came from. '$1M' and
    '1 Million USD' give the same key. Years and years of experience are left
    to their own checks."""
    found = {}
    text = re.sub(r"\b(?:19|20)\d{2}\b", " ", text)
    text = re.sub(r"\d+\+?\s*(?:-\s*\d+\s*)?(?:years?|yrs)\b", " ", text, flags=re.IGNORECASE)
    for match in _NUMBER.finditer(text):
        value = float(match.group(1).replace(",", ""))
        value *= _MAGNITUDE.get((match.group(2) or "").lower(), 1)
        unit = (match.group(3) or "").lower()
        unit = _UNITS.get(unit, _UNITS.get(unit.rstrip("s"), ""))
        found[(value, unit)] = match.group(0).strip()
    for pattern, key in _WORD_NUMBERS:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            found[key] = match.group(0)
    return found


# --- Gates -------------------------------------------------------------------

def check_years_of_experience(cv: OptimizedCV, master: dict, today: Optional[date] = None) -> CheckResult:
    """The headline years must match the career length, neither inflated nor cut down."""
    today = today or date.today()
    start = min(int(re.search(r"\b(?:19|20)\d{2}\b", r["dates"]).group()) for r in master["work_experience"])
    truth = today.year - start
    text = " ".join([cv.summary, *(e.role_summary for e in cv.experience)])
    claims = [int(n) for n in re.findall(r"(\d+)\+?\s*(?:years?|yrs)\b", text, re.IGNORECASE)]
    problems = []
    if claims and max(claims) > truth:
        problems.append(f"Claims {max(claims)} years, master CV supports {truth}")
    if claims and max(claims) < truth - YOE_TOLERANCE:
        problems.append(f"Says only {max(claims)} years, master CV supports {truth}")
    return _gate("years_of_experience", problems)


def check_numbers(cv: OptimizedCV, master: dict) -> CheckResult:
    """Every number must be in the master CV, and under the same employer."""
    problems = []
    for exp in cv.experience:
        allowed = extract_numbers(employer_records(master, exp.company))
        for key, words in extract_numbers(_role_text(exp)).items():
            if key not in allowed:
                problems.append(f"{exp.company}: '{words}' is not in the master CV for this employer")
    allowed = extract_numbers(_dump(master))
    for key, words in extract_numbers(cv.summary).items():
        if key not in allowed:
            problems.append(f"Summary: '{words}' is not in the master CV")
    return _gate("numbers_supported", problems)


def check_employment_facts(cv: OptimizedCV, master: dict) -> CheckResult:
    """Employers, titles, dates and degrees must match, with none missing or out of order."""
    problems, order = [], []
    roles = master["work_experience"]
    for exp in cv.experience:
        index = next(
            (i for i, r in enumerate(roles)
             if i not in order and _same_company(r["company"], exp.company) and _norm(r["dates"]) == _norm(exp.dates)),
            None,
        )
        if index is None:
            problems.append(f"No master record for {exp.company}, {exp.dates}")
            continue
        order.append(index)
        if _norm(exp.job_title) not in _norm(roles[index]["title"]):
            problems.append(f"{exp.company}: title '{exp.job_title}' should be '{roles[index]['title']}'")
    if order != sorted(order):
        problems.append("Roles are not in reverse date order")
    problems += [f"Missing role: {r['title']}, {r['company']}" for i, r in enumerate(roles) if i not in order]
    for edu in cv.education:
        if not any(
            _norm(edu.degree) in _norm(m["degree"]) and _same_company(m["institution"], edu.institution)
            and re.findall(r"\d{4}", str(edu.completion_year))[-1:] == re.findall(r"\d{4}", m["dates"])[-1:]
            for m in master["education"]
        ):
            problems.append(f"Education does not match: {edu.degree}, {edu.institution}, {edu.completion_year}")
    return _gate("employment_facts", problems)


def check_tools(cv: OptimizedCV, master: dict) -> CheckResult:
    """Any recognised technology in the CV must be somewhere in the master CV."""
    text = "\n".join([cv.summary, *cv.skills, *(_role_text(e) for e in cv.experience)])
    invented = sorted(find_terms(text) - master_terms(master))
    return _gate("tools_supported", [f"'{t}' is not in the master CV" for t in invented])


def check_risky_claims(cv: OptimizedCV, master: dict) -> CheckResult:
    """Words such as real-time need support under the same employer."""
    problems = []
    sections = [(e.company, _role_text(e), employer_records(master, e.company)) for e in cv.experience]
    sections.append(("Summary", cv.summary, _dump(master)))
    for where, text, source in sections:
        for claim, pattern in RISKY_CLAIMS.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match and not re.search(pattern, source, re.IGNORECASE):
                problems.append(f"{where}: '{match.group(0)}' ({claim}) has no support")
    return _gate("risky_claims", problems)


def check_contact(cv_md: str, master: dict) -> CheckResult:
    contact = master.get("contact", {})
    missing = [f for f in ("email", "location") if contact.get(f) and contact[f] not in cv_md]
    return _gate("contact_details", [f"No {f} on the CV" for f in missing])


def check_rendering(cv: OptimizedCV, cv_md: str) -> CheckResult:
    """The converted page must hold every role, and every bullet as a real list item."""
    html = markdown(cv_md)
    expected = {
        "li": len(cv.skills) + len(cv.education) + sum(len(e.project_highlight or []) for e in cv.experience),
        "h3": len(cv.experience),
    }
    problems = []
    for tag, count in expected.items():
        actual = len(re.findall(rf"<{tag}>", html))
        if actual != count:
            problems.append(f"Expected {count} <{tag}> on the page, found {actual}")
    return _gate("rendering", problems)


def check_search_health(state: dict) -> CheckResult:
    """A failed web search must be visible, not passed on as if it were research."""
    fields = ("company_research", "best_practices_research", "competing_candidates_research")
    return _gate("search_health", [
        f"{f}: {str(state.get(f))[:200] or 'empty'}" for f in fields
        if not state.get(f) or str(state[f]).startswith("SEARCH_FAILED")
    ])


# --- Scores ------------------------------------------------------------------

def score_jd_coverage(cv: OptimizedCV, master: dict, jd_text: str) -> CheckResult:
    """Of the job's technical terms that the master CV can support, the share on the CV.
    Terms the master CV cannot support are listed as gaps and never lower the score,
    so the agent gains nothing by inventing them."""
    wanted, supported = find_terms(jd_text), master_terms(master)
    text = "\n".join([cv.summary, *cv.skills, *(_role_text(e) for e in cv.experience)])
    reachable = wanted & supported
    missed = sorted(reachable - find_terms(text))
    score = 100 * (1 - len(missed) / len(reachable)) if reachable else None
    evidence = [f"Missed: {t}" for t in missed]
    evidence += [f"Real gap: {t}" for t in sorted(wanted - supported)]
    return CheckResult(name="jd_coverage", kind="score", status="pass", score=score, evidence=evidence)


def score_skills_shown(cv: OptimizedCV) -> CheckResult:
    """Share of listed technical skills that a reader can see used in a role."""
    listed = find_terms("\n".join(cv.skills))
    shown = find_terms("\n".join(_role_text(e) for e in cv.experience))
    missing = sorted(listed - shown)
    score = 100 * (1 - len(missing) / len(listed)) if listed else None
    return CheckResult(name="skills_shown", kind="score", status="pass", score=score,
                       evidence=[f"Listed, not shown in any role: {t}" for t in missing])


def score_readability(cv: OptimizedCV, cv_md: str) -> CheckResult:
    """Starts at 100 and loses 20 for each limit broken."""
    bullets = [b for e in cv.experience for b in (e.project_highlight or [])]
    problems = [
        f"{e.company}: {len(e.project_highlight)} bullets" for e in cv.experience
        if len(e.project_highlight or []) > MAX_BULLETS_PER_ROLE
    ]
    problems += [f"Bullet over {MAX_BULLET_WORDS} words: {b[:60]}" for b in bullets if len(b.split()) > MAX_BULLET_WORDS]
    if len(bullets) > MAX_BULLETS:
        problems.append(f"{len(bullets)} bullets in total")
    if len(cv_md.split()) > MAX_WORDS:
        problems.append(f"{len(cv_md.split())} words")
    return CheckResult(name="readability", kind="score", status="pass",
                       score=max(0, 100 - 20 * len(problems)), evidence=problems)


def run_checks(cv: OptimizedCV, cv_md: str, master: dict, jd_text: str,
               state: Optional[dict] = None, today: Optional[date] = None) -> List[CheckResult]:
    results = [
        check_years_of_experience(cv, master, today),
        check_numbers(cv, master),
        check_employment_facts(cv, master),
        check_tools(cv, master),
        check_risky_claims(cv, master),
        check_contact(cv_md, master),
        check_rendering(cv, cv_md),
        score_jd_coverage(cv, master, jd_text),
        score_skills_shown(cv),
        score_readability(cv, cv_md),
    ]
    if state is not None:
        results.append(check_search_health(state))
    return results
