"""
Base Agent class for FTTP Agentic AI Platform
All agents inherit from this base class
"""

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from enum import Enum

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")


class AgentStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class AgentResult:
    agent_name: str
    status: AgentStatus
    data: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    execution_time_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "agent_name": self.agent_name,
            "status": self.status.value,
            "data": self.data,
            "errors": self.errors,
            "warnings": self.warnings,
            "execution_time_ms": self.execution_time_ms,
            "metadata": self.metadata,
        }


class BaseAgent(ABC):
    """Abstract base for all agents in the FTTP platform."""

    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        self.logger = logging.getLogger(name)
        self.status = AgentStatus.IDLE

    def run(self, context: Dict[str, Any]) -> AgentResult:
        self.status = AgentStatus.RUNNING
        self.logger.info(f"Starting → {self.description or self.name}")
        start = time.perf_counter()
        try:
            result = self._execute(context)
            elapsed = (time.perf_counter() - start) * 1000
            result.execution_time_ms = round(elapsed, 2)
            self.status = result.status
            self.logger.info(
                f"Done [{result.status.value}] in {elapsed:.1f}ms"
                + (f" — errors: {result.errors}" if result.errors else "")
            )
            return result
        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1000
            self.status = AgentStatus.FAILED
            self.logger.error(f"Unhandled exception: {exc}", exc_info=True)
            return AgentResult(
                agent_name=self.name,
                status=AgentStatus.FAILED,
                errors=[str(exc)],
                execution_time_ms=round(elapsed, 2),
            )

    @abstractmethod
    def _execute(self, context: Dict[str, Any]) -> AgentResult: ...