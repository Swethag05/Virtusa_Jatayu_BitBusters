"""
Orchestrator Agent
Controls the full FTTP cost estimation workflow,
routing context between all specialist agents.
"""

import time
import logging
from typing import Any, Dict, Optional

from agents.base_agent import AgentResult, AgentStatus
from agents.data_retrieval_agent import DataRetrievalAgent
from agents.cost_estimation_agent import CostEstimationAgent
from agents.qa_validation_agent import QAValidationAgent
from agents.explanation_agent import ExplanationAgent

logger = logging.getLogger("OrchestratorAgent")


class OrchestratorAgent:
    """
    Master controller for the FTTP Agentic AI Platform.

    Workflow:
      1. DataRetrievalAgent    → validate & enrich planner inputs
      2. CostEstimationAgent   → ML-based cost prediction
      3. QAValidationAgent     → anomaly detection & business rules
      4. ExplanationAgent      → LLM/rule-based narrative
    """

    def __init__(self):
        self.data_agent = DataRetrievalAgent()
        self.cost_agent = CostEstimationAgent()
        self.qa_agent = QAValidationAgent()
        self.explanation_agent = ExplanationAgent()
        logger.info("OrchestratorAgent initialised — 4 specialist agents ready")

    def run(self, planner_input: Dict[str, Any]) -> Dict[str, Any]:
        start_time = time.perf_counter()
        pipeline_log = []
        context: Dict[str, Any] = {"planner_input": planner_input}

        logger.info(f"=== Starting FTTP estimation workflow for site: {planner_input.get('site_id')} ===")

        # ── STEP 1: Data Retrieval ──────────────────────────────────────────
        result_1 = self.data_agent.run(context)
        pipeline_log.append(result_1.to_dict())

        if result_1.status == AgentStatus.FAILED:
            return self._failure_response(pipeline_log, result_1.errors, start_time)

        context["processed_input"] = result_1.data["processed_input"]

        # ── STEP 2: Cost Estimation ─────────────────────────────────────────
        result_2 = self.cost_agent.run(context)
        pipeline_log.append(result_2.to_dict())

        if result_2.status == AgentStatus.FAILED:
            return self._failure_response(pipeline_log, result_2.errors, start_time)

        context["estimation"] = result_2.data["estimation"]

        # ── STEP 3: QA Validation ───────────────────────────────────────────
        result_3 = self.qa_agent.run(context)
        pipeline_log.append(result_3.to_dict())
        context["qa_result"] = result_3.data

        # QA failure is non-blocking — we annotate but continue
        if result_3.status == AgentStatus.FAILED:
            logger.warning(f"QA failed: {result_3.errors}")

        # ── STEP 4: Explanation ─────────────────────────────────────────────
        result_4 = self.explanation_agent.run(context)
        pipeline_log.append(result_4.to_dict())

        # ── Final Assembly ──────────────────────────────────────────────────
        total_ms = round((time.perf_counter() - start_time) * 1000, 1)
        estimation = context["estimation"]
        qa_data = context["qa_result"]

        all_warnings = (
            result_1.warnings + result_2.warnings +
            result_3.warnings + result_4.warnings
        )

        response = {
            "success": True,
            "site_id": planner_input.get("site_id"),
            "workflow_time_ms": total_ms,
            "result": {
                "predicted_total_cost": estimation["predicted_total_cost"],
                "confidence_interval": {
                    "low": estimation["confidence_low"],
                    "high": estimation["confidence_high"],
                },
                "cost_per_premise": estimation["cost_per_premise"],
                "cost_per_km": estimation["cost_per_km"],
                "cost_breakdown": estimation["cost_breakdown"],
                "qa_status": qa_data.get("qa_status", "UNKNOWN"),
                "confidence_score": qa_data.get("confidence_score", 0),
                "qa_flags": qa_data.get("flags", []),
                "explanation": result_4.data.get("explanation", ""),
                "key_cost_drivers": result_4.data.get("key_cost_drivers", []),
                "model_info": estimation.get("model_metadata", {}),
            },
            "processed_input": context["processed_input"],
            "warnings": all_warnings,
            "pipeline_log": pipeline_log,
        }

        logger.info(
            f"=== Workflow complete in {total_ms}ms | "
            f"Cost: £{estimation['predicted_total_cost']:,.0f} | "
            f"QA: {qa_data.get('qa_status')} ==="
        )
        return response

    def _failure_response(self, pipeline_log, errors, start_time) -> dict:
        return {
            "success": False,
            "error": "; ".join(errors),
            "workflow_time_ms": round((time.perf_counter() - start_time) * 1000, 1),
            "pipeline_log": pipeline_log,
        }