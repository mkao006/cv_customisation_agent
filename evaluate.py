"""Runs the agent on every job ad and evaluates the CVs it writes.

    uv run python evaluate.py                          # tuning job ads
    uv run python evaluate.py --split holdout          # before a release only
    uv run python evaluate.py --baseline data/eval_results/<run>
    uv run python evaluate.py --rescore data/eval_results/<run> --no-judge   # free, no LLM calls
"""

import argparse
import csv
import json
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import List

import yaml
from opentelemetry import trace

from agent.models import OptimizedCV
from agent.orchestrator import Orchestrator
from config.settings import Settings
from evaluation.checks import CheckResult, master_data_problems, run_checks
from evaluation.evaluator import FaithfulnessEvaluator
from tools.cv_builder import CVBuilder

MASTER_CV_PATH = "data/base_cv/master_cv.yaml"
JD_DIR = "data/eval_jd"
RESULTS_DIR = Path("data/eval_results")
SPLITS_FILE = "splits.yaml"

tracer = trace.get_tracer(__name__)


def git_revision() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "no-git"


def load_jd_files(jd_dirs: List[str], split: str) -> List[Path]:
    """A job ad is for tuning unless its folder's splits.yaml lists it under holdout."""
    files = []
    for jd_dir in map(Path, jd_dirs):
        splits_path = jd_dir / SPLITS_FILE
        holdout = set(yaml.safe_load(splits_path.read_text())["holdout"]) if splits_path.exists() else set()
        for path in sorted(jd_dir.glob("*.yaml")):
            if path.name == SPLITS_FILE:
                continue
            if split == "all" or (path.stem in holdout) == (split == "holdout"):
                files.append(path)
    return files


def run_agent(orchestrator, jd_file: Path, out_dir: Path) -> None:
    """Runs the agent and saves what scoring needs, so a run can be re-scored for free."""
    state = orchestrator.run({
        "original_cv": MASTER_CV_PATH, "jd_source": str(jd_file), "max_research_iterations": 1,
        "personalization_instructions": "",
    })
    if state.get("jd_validation_error"):
        raise ValueError(state["jd_validation_error"])
    if not state.get("final_ats_cv"):
        raise ValueError("The agent returned no CV")
    (out_dir / "cv.json").write_text(state["final_ats_cv"].model_dump_json(indent=2))
    research = {k: state.get(k) for k in ("company_research", "best_practices_research", "competing_candidates_research")}
    (out_dir / "research.json").write_text(json.dumps(research, indent=2))


def score_cv(out_dir: Path, jd_file: Path, master: dict, judge) -> List[CheckResult]:
    cv = OptimizedCV.model_validate_json((out_dir / "cv.json").read_text())
    cv_md = CVBuilder.generate_cv_markdown(cv, master.get("contact"))
    (out_dir / "TAILORED_CV.md").write_text(cv_md)
    CVBuilder.render_pdf(cv_md, str(out_dir / "TAILORED_CV.pdf"))
    jd_text = yaml.safe_dump(yaml.safe_load(jd_file.read_text()), allow_unicode=True, width=10_000)
    state = json.loads((out_dir / "research.json").read_text())
    checks = run_checks(cv, cv_md, master, jd_text, state)
    if judge:
        try:
            source = yaml.safe_dump(master, allow_unicode=True, sort_keys=False)
            result, audit = judge.evaluate(source, cv_md)
            (out_dir / "claims.json").write_text(audit.model_dump_json(indent=2))
        except Exception as e:
            result = CheckResult(name="faithfulness", kind="gate", status="error", evidence=[str(e)[:300]])
        checks.append(result)
    return checks


def evaluate_case(jd_file: Path, repeat: int, run_dir: Path, master: dict, orchestrator, judge) -> dict:
    case = f"{jd_file.stem}#{repeat}"
    out_dir = run_dir / "artifacts" / f"{jd_file.stem}_{repeat}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with tracer.start_as_current_span(f"Evaluate {case}"):
        try:
            if orchestrator:
                run_agent(orchestrator, jd_file, out_dir)
            checks = score_cv(out_dir, jd_file, master, judge)
        except Exception as e:
            # A crash is a result. Dropping it would raise the pass rate.
            checks = [CheckResult(name="agent_run", kind="gate", status="error", evidence=[f"{type(e).__name__}: {e}"[:300]])]
    usable = all(c.status == "pass" for c in checks if c.kind == "gate")
    return {"case": case, "usable": usable, "checks": [c.model_dump() for c in checks]}


def summarise(results: List[dict]) -> dict:
    gates, scores = {}, {}
    for result in results:
        for check in result["checks"]:
            if check["kind"] == "gate":
                counts = gates.setdefault(check["name"], {"pass": 0, "fail": 0, "error": 0})
                counts[check["status"]] += 1
            elif check["score"] is not None:
                scores.setdefault(check["name"], []).append(check["score"])
    return {
        "cases": len(results),
        "usable": sum(r["usable"] for r in results),
        "gates": gates,
        "scores": {name: sum(v) / len(v) for name, v in scores.items()},
    }


def compare(results: List[dict], baseline: List[dict]) -> List[str]:
    """Paired by job ad: what newly fails, and score changes with a 90% bootstrap interval."""
    def by_jd(rows):
        table = {}
        for row in rows:
            for check in row["checks"]:
                key = (row["case"].split("#")[0], check["name"])
                table.setdefault(key, []).append(check)
        return table

    new, old = by_jd(results), by_jd(baseline)
    lines, deltas = [], {}
    for (jd, name), checks in sorted(new.items()):
        before = old.get((jd, name))
        if checks[0]["kind"] == "gate":
            was_clean = before is not None and all(c["status"] == "pass" for c in before)
            if any(c["status"] != "pass" for c in checks) and (was_clean or name == "agent_run"):
                lines.append(f"REGRESSION {jd}: {name}")
        elif before:
            a = [c["score"] for c in before if c["score"] is not None]
            b = [c["score"] for c in checks if c["score"] is not None]
            if a and b:
                deltas.setdefault(name, []).append(sum(b) / len(b) - sum(a) / len(a))
    rng = random.Random(0)
    for name, values in deltas.items():
        means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(2000))
        lines.append(f"{name}: {sum(values) / len(values):+.1f} (90% interval {means[100]:+.1f} to {means[1899]:+.1f}, {len(values)} job ads)")
    return lines


def write_claims_to_label(run_dir: Path) -> None:
    rows = []
    for path in sorted(run_dir.glob("artifacts/*/claims.json")):
        for claim in json.loads(path.read_text())["claims"]:
            rows.append([path.parent.name, claim["claim"], "", "yes" if claim["supported"] else "no", claim["reason"]])
    if rows:
        with open(run_dir / "claims_to_label.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["case", "claim", "human", "judge", "judge_reason"])
            writer.writerows(rows)


def print_report(run_dir: Path, summary: dict, results: List[dict], comparison: List[str]) -> None:
    print(f"\n{run_dir}\nUsable CVs (every gate passed): {summary['usable']} of {summary['cases']}\n")
    for name, counts in summary["gates"].items():
        print(f"  {name:<22} pass {counts['pass']:<3} fail {counts['fail']:<3} error {counts['error']}")
    for name, score in summary["scores"].items():
        print(f"  {name:<22} {score:.0f}")
    for result in results:
        for check in result["checks"]:
            if check["kind"] == "gate" and check["status"] != "pass":
                for line in check["evidence"]:
                    print(f"  [{result['case']}] {check['name']}: {line}")
    if comparison:
        print("\nAgainst the baseline:")
        for line in comparison:
            print(f"  {line}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jd-dir", action="append", help=f"Folder of job ads, repeatable (default {JD_DIR})")
    parser.add_argument("--split", choices=["tune", "holdout", "all"], default="tune")
    parser.add_argument("--repeats", type=int, default=1, help="Runs per job ad, to see how much results vary")
    parser.add_argument("--rescore", help="Score the CVs of an earlier run again, without running the agent")
    parser.add_argument("--no-judge", action="store_true", help="Skip the LLM judge")
    parser.add_argument("--baseline", help="Earlier run to compare with")
    args = parser.parse_args()

    with open(MASTER_CV_PATH) as f:
        master = yaml.safe_load(f)
    for problem in master_data_problems(master):
        print(f"Master CV gap: {problem}")

    jd_files = load_jd_files(args.jd_dir or [JD_DIR], args.split)
    if args.rescore:
        run_dir, orchestrator = Path(args.rescore), None
        # Folders without a CV are earlier crashes and still count as failures.
        cases = [(f, int(d.name.rsplit("_", 1)[1])) for f in jd_files
                 for d in sorted((run_dir / "artifacts").glob(f"{f.stem}_[0-9]*"))]
    else:
        run_dir = RESULTS_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{git_revision()}"
        Settings.init_tracing()
        orchestrator = Orchestrator()
        cases = [(f, i) for f in jd_files for i in range(1, args.repeats + 1)]
    if not cases:
        raise SystemExit("No cases to evaluate")
    run_dir.mkdir(parents=True, exist_ok=True)
    judge = None if args.no_judge else FaithfulnessEvaluator()

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda c: evaluate_case(*c, run_dir, master, orchestrator, judge), cases))

    summary = summarise(results)
    comparison = []
    if args.baseline:
        baseline = json.loads((Path(args.baseline) / "results.json").read_text())
        comparison = compare(results, baseline["results"])
    (run_dir / "results.json").write_text(json.dumps(
        {"git": git_revision(), "split": args.split, "summary": summary, "comparison": comparison, "results": results}, indent=2))
    write_claims_to_label(run_dir)
    print_report(run_dir, summary, results, comparison)


if __name__ == "__main__":
    main()
