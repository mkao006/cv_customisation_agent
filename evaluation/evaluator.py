"""LLM judge for what the deterministic checks cannot see, such as an inflated role."""

from agent.llm_client import LLMClient
from config.settings import Settings
from evaluation.checks import CheckResult
from evaluation.models import FaithfulnessAudit


class FaithfulnessEvaluator:
    """Checks each claim in a tailored CV against the master CV.

    Uses a different model family from the agent to avoid same-model bias, and
    temperature 0 so that a changed result means a changed CV.
    """

    PROMPT = """You are a precise document auditor. Compare a tailored CV with its source, the master CV.

MASTER CV:
{source_text}

TAILORED CV:
{generated_cv}

Split the tailored CV into single factual claims and list every one of them.
Mark a claim as not supported if it is:
- Contradictory: it differs from the master CV, for example in a date, title or employer.
- Unsupported: the master CV does not mention it.
- Embellished: it makes the work sound bigger than the master CV does, for example
  "led" for "contributed", or a batch system described as real-time.
- Misplaced: it is true of a different employer or project.

Synonyms and different date formats are fine. General opinions such as "strong communicator" are not
factual claims, so leave them out.
"""

    def __init__(self, model_name: str = None):
        self.llm_client = LLMClient(model_name=model_name or Settings.FAITHFULNESS_MODEL, temperature=0)

    def evaluate(self, source_text: str, generated_cv: str, config=None) -> tuple[CheckResult, FaithfulnessAudit]:
        """Raises if the judge fails, so that a broken judge never looks like a score."""
        prompt = self.PROMPT.format(source_text=source_text, generated_cv=generated_cv)
        audit = self.llm_client.with_structured_output(FaithfulnessAudit).invoke(prompt, config=config)
        if not audit or not audit.claims:
            raise ValueError("The faithfulness judge returned no claims")
        problems = [f"{c.claim}: {c.reason}" for c in audit.claims if not c.supported]
        result = CheckResult(
            name="faithfulness",
            kind="gate",
            status="fail" if problems else "pass",
            score=100 * (1 - len(problems) / len(audit.claims)),
            evidence=problems,
        )
        return result, audit
