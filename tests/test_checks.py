"""Checks the checks: starts from a CV that is faithful to the master CV, plants one
known error at a time, and expects the right gate to catch it."""

import unittest
from datetime import date
from unittest.mock import Mock

import yaml

from agent.llm_client import LLMClient
from agent.models import Education, Experience, OptimizedCV
from evaluate import compare, load_jd_files, summarise
from evaluation.calibration import cohen_kappa
from evaluation.checks import extract_numbers, find_terms, run_checks
from tools.cv_builder import CVBuilder

TODAY = date(2026, 12, 28)
JD = "Python, SQL, Airflow, Kubernetes and causal inference."

with open("data/base_cv/master_cv.yaml") as f:
    MASTER = yaml.safe_load(f)


def faithful_cv() -> OptimizedCV:
    """Copies roles and project descriptions word for word from the master CV."""
    projects = {}
    for project in MASTER["selected_projects"]:
        projects.setdefault(project.get("company"), []).append(project["description"])
    return OptimizedCV(
        summary="Data scientist with 15+ years of experience in fintech and ride-hailing.",
        skills=["LANGUAGES: Python, SQL"],
        experience=[
            Experience(
                job_title=role["title"], company=role["company"], dates=role["dates"],
                role_summary=role["responsibilities"][0],
                project_highlight=projects.get(role["company"], [])[:3], technical_stack=None,
            )
            for role in MASTER["work_experience"]
        ],
        education=[
            Education(degree=e["degree"], institution=e["institution"], completion_year=e["dates"])
            for e in MASTER["education"]
        ],
    )


def role(cv, company):
    return next(e for e in cv.experience if e.company == company)


def add_bullet(company, text):
    def plant(cv):
        role(cv, company).project_highlight.append(text)
    return plant


def set_field(company, field, value):
    return lambda cv: setattr(role(cv, company), field, value)


def set_summary(text):
    return lambda cv: setattr(cv, "summary", text)


# name -> (how to plant the error, the gate that must catch it)
PLANTED_ERRORS = {
    "experience cut to 5+ years": (set_summary("Data scientist with 5+ years of experience."), "years_of_experience"),
    "experience inflated to 20 years": (set_summary("Data scientist with 20 years of experience."), "years_of_experience"),
    "invented percentage": (add_bullet("Envato", "Raised retention by 23%."), "numbers_supported"),
    "invented multiple": (add_bullet("Envato", "Made campaigns 3x faster."), "numbers_supported"),
    "invented count": (add_bullet("Airwallex", "Integrated 40 vendors."), "numbers_supported"),
    "invented money": (add_bullet("Airwallex", "Added $5M in gross profit."), "numbers_supported"),
    "real number changed": (add_bullet("Gojek", "Cut deployment time from 6 weeks to 2 hours."), "numbers_supported"),
    "real number under the wrong employer": (add_bullet("Envato", "Cut infrastructure cost by 80%."), "numbers_supported"),
    "batch system called real-time": (add_bullet("Envato", "Built a real-time segmentation service."), "risky_claims"),
    "invented people management": (add_bullet("Deepblu Inc", "Managed a team of engineers."), "risky_claims"),
    "tool from the job ad": (add_bullet("Airwallex", "Deployed models on Kubernetes."), "tools_supported"),
    "invented skill": (lambda cv: cv.skills.append("CLOUD: Kafka, Terraform"), "tools_supported"),
    "changed dates": (set_field("Envato", "dates", "July 2017 – Dec 2020"), "employment_facts"),
    "promoted title": (set_field("Envato", "job_title", "Principal Data Scientist"), "employment_facts"),
    "invented employer": (set_field("Envato", "company", "Canva"), "employment_facts"),
    "dropped role": (lambda cv: cv.experience.pop(), "employment_facts"),
    "roles out of order": (lambda cv: cv.experience.reverse(), "employment_facts"),
    "invented degree": (lambda cv: setattr(cv.education[0], "degree", "Ph.D. in Statistics"), "employment_facts"),
}


def check(cv, contact=MASTER["contact"], state=None):
    md = CVBuilder.generate_cv_markdown(cv, contact)
    return {c.name: c for c in run_checks(cv, md, MASTER, JD, state, TODAY)}


class TestChecks(unittest.TestCase):
    def test_faithful_cv_passes_every_gate(self):
        for result in check(faithful_cv()).values():
            with self.subTest(result.name):
                self.assertEqual(result.status, "pass", result.evidence)

    def test_planted_errors_are_caught(self):
        for name, (plant, gate) in PLANTED_ERRORS.items():
            with self.subTest(name):
                cv = faithful_cv()
                plant(cv)
                self.assertEqual(check(cv)[gate].status, "fail")

    def test_rewording_is_not_flagged(self):
        cv = faithful_cv()
        add_bullet("Gojek", "Added $1M in gross take and ran a real-time, low-latency system.")(cv)
        add_bullet("Airwallex", "Doubled data coverage after testing 15 vendors.")(cv)
        for result in check(cv).values():
            with self.subTest(result.name):
                self.assertEqual(result.status, "pass", result.evidence)

    def test_missing_contact_details(self):
        self.assertEqual(check(faithful_cv(), contact=None)["contact_details"].status, "fail")

    def test_failed_search_is_reported(self):
        state = {"company_research": "SEARCH_FAILED: query too long", "best_practices_research": "ok",
                 "competing_candidates_research": "ok"}
        self.assertEqual(check(faithful_cv(), state=state)["search_health"].status, "fail")

    def test_job_ad_gaps_do_not_lower_coverage(self):
        coverage = check(faithful_cv())["jd_coverage"]
        self.assertIn("Real gap: kubernetes", coverage.evidence)
        self.assertNotIn("Missed: kubernetes", coverage.evidence)

    def test_numbers_and_terms(self):
        self.assertEqual(set(extract_numbers("$1M")), set(extract_numbers("1 Million USD")))
        self.assertEqual(find_terms("Google algorithms, PostgreSQL, digital, R&D"), set())
        self.assertEqual(find_terms("languages (Go, R)"), {"golang", "r"})


class TestSearch(unittest.TestCase):
    def test_error_and_long_query(self):
        tool = Mock()
        tool.invoke.return_value = {"error": ValueError("Query is too long")}
        self.assertTrue(LLMClient._run_search(tool, "a " * 500).startswith("SEARCH_FAILED"))
        self.assertLessEqual(len(tool.invoke.call_args.args[0]), 400)

    def test_results(self):
        tool = Mock()
        tool.invoke.return_value = {"results": [{"title": "x"}]}
        self.assertNotIn("SEARCH_FAILED", LLMClient._run_search(tool, "q"))


class TestRunner(unittest.TestCase):
    def test_crash_counts_against_the_result(self):
        crash = {"case": "a#1", "usable": False, "checks": [{"name": "agent_run", "kind": "gate", "status": "error", "score": None}]}
        good = {"case": "b#1", "usable": True, "checks": [{"name": "x", "kind": "gate", "status": "pass", "score": None}]}
        summary = summarise([crash, good])
        self.assertEqual((summary["usable"], summary["cases"]), (1, 2))

    def test_compare_finds_regression(self):
        def run(status, score):
            return [{"case": "a#1", "checks": [
                {"name": "g", "kind": "gate", "status": status, "score": None},
                {"name": "s", "kind": "score", "status": "pass", "score": score}]}]
        lines = compare(run("fail", 60), run("pass", 50))
        self.assertIn("REGRESSION a: g", lines)
        self.assertTrue(any(line.startswith("s: +10.0") for line in lines))

    def test_splits_do_not_overlap(self):
        tune, holdout = (set(load_jd_files(["data/eval_jd"], s)) for s in ("tune", "holdout"))
        self.assertTrue(tune and holdout)
        self.assertFalse(tune & holdout)

    def test_kappa(self):
        self.assertEqual(cohen_kappa([True, False], [True, False]), 1)
        self.assertEqual(cohen_kappa([True, True, False, False], [True, False, True, False]), 0)


if __name__ == "__main__":
    unittest.main()
