from typing import Literal, Optional

from pydantic import BaseModel, Field


AgentStepStatus = Literal["success", "skipped", "failed"]


class AgentStep(BaseModel):
    name: str
    status: AgentStepStatus
    summary: str


class TraceNode(BaseModel):
    """A node in the agent execution trace tree.

    The report workflow is currently linear, so the trace is a single chain;
    but the recursive structure lets future branching workflows emit a real
    tree without changing the response contract.
    """

    step: str
    status: AgentStepStatus
    summary: str
    children: list["TraceNode"] = []


class AgentReportRequest(BaseModel):
    topic: str = Field(min_length=3)


class AgentReportResponse(BaseModel):
    report: str
    steps: list[AgentStep]
    sources: list[str]
    trace_tree: Optional[TraceNode] = None
