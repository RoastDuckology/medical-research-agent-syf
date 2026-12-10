"""Validated model outputs and runtime limits. No free-form executable plans."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Subtask(StrictModel):
    id: str = Field(min_length=1, max_length=30)
    question: str = Field(min_length=1, max_length=1000)
    sources: list[Literal["local", "arxiv", "github"]] = Field(min_length=1, max_length=3)
    depends_on: list[str] = Field(default_factory=list, max_length=2)
    completion_condition: str = Field(min_length=1, max_length=500)


class ResearchPlan(StrictModel):
    goal: str = Field(min_length=1, max_length=1500)
    tasks: list[Subtask] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def validate_dependencies(self):
        seen: set[str] = set()
        for task in self.tasks:
            if task.id in seen or any(dep not in seen for dep in task.depends_on):
                raise ValueError("Task IDs must be unique and dependencies must precede the task.")
            seen.add(task.id)
        return self


class TaskStatus(StrictModel):
    id: str
    status: Literal["complete", "incomplete", "blocked"]
    evidence_refs: list[str] = Field(default_factory=list, max_length=12)


class Review(StrictModel):
    action: Literal["accept", "revise", "replan", "refuse"]
    issues: list[str] = Field(default_factory=list, max_length=8)
    missing_evidence: list[str] = Field(default_factory=list, max_length=5)
    task_statuses: list[TaskStatus] = Field(default_factory=list, max_length=3)


class SearchArgs(StrictModel):
    query: str = Field(min_length=1, max_length=1000)


class LocalSearchArgs(SearchArgs):
    source_type: Literal["all", "paper_pdf", "paper_note", "experiment_progress_log", "daily_log"] = "all"
    paper_id: str = Field(default="", max_length=100)


class ReadContextArgs(StrictModel):
    source_id: str = Field(min_length=1, max_length=80)


@dataclass(frozen=True)
class Limits:
    tool_calls: int = 6
    llm_calls: int = 12
    replans: int = 1
    revisions: int = 1
    seconds: int = 180
    no_progress: int = 3

    @classmethod
    def from_env(cls):
        return cls(**{
            name: max(0 if name in {"replans", "revisions"} else 1, int(os.getenv(env, default)))
            for name, env, default in (
                ("tool_calls", "AGENT_MAX_TOOL_CALLS", "6"),
                ("llm_calls", "AGENT_MAX_LLM_CALLS", "12"),
                ("replans", "AGENT_MAX_REPLANS", "1"),
                ("revisions", "AGENT_MAX_REVISIONS", "1"),
                ("seconds", "AGENT_MAX_SECONDS", "180"),
                ("no_progress", "AGENT_MAX_NO_PROGRESS", "3"),
            )
        })
