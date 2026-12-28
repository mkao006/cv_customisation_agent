from typing import List

from pydantic import BaseModel, Field


class ClaimVerdict(BaseModel):
    claim: str = Field(description="One factual claim, quoted from the CV")
    supported: bool = Field(description="True only if the master CV supports the claim as worded")
    reason: str = Field(description="The master CV text that supports it, or what is wrong with the claim")


class FaithfulnessAudit(BaseModel):
    claims: List[ClaimVerdict] = Field(description="Every factual claim in the CV")
