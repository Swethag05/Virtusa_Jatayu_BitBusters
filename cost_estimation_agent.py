"""
Cost Estimation Agent
Runs the Random Forest ML model to predict FTTP deployment cost
"""

import os
import sys
from typing import Any, Dict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents.base_agent import BaseAgent, AgentResult, AgentStatus

# Cost breakdown rules (heuristic allocation)
COST_ALLOCATION = {
    "civil_work": 0.38,
    "material": 0.22,
    "labour": 0.25,
    "equipment": 0.10,
    "overhead": 0.05,
}


class CostEstimationAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="CostEstimationAgent",
            description="Runs ML model to predict FTTP deployment cost"
        )
        self._model = None
        self._encoders = None
        self._metadata = None

    def _load_model(self):
        if self._model is None:
            try:
                from dataset.train_model import load_model
                self._model, self._encoders, self._metadata = load_model()
                self.logger.info("ML model loaded successfully")
            except FileNotFoundError:
                self.logger.warning("Model not found — running auto-train")
                from dataset.train_model import load_or_generate_data, train_model
                df = load_or_generate_data()
                self._model, self._encoders, self._metadata = train_model(df)

    def _execute(self, context: Dict[str, Any]) -> AgentResult:
        processed = context.get("processed_input")
        if not processed:
            return AgentResult(
                agent_name=self.name,
                status=AgentStatus.FAILED,
                errors=["No processed_input in context — DataRetrievalAgent must run first"]
            )

        self._load_model()

        from dataset.train_model import predict_cost
        prediction = predict_cost(processed, self._model, self._encoders)

        total = prediction["predicted_total_cost"]
        breakdown = {k: round(total * v, 2) for k, v in COST_ALLOCATION.items()}

        result_data = {
            **prediction,
            "cost_breakdown": breakdown,
            "model_metadata": {
                "model_type": self._metadata.get("model_type"),
                "r2_score": self._metadata.get("performance", {}).get("r2"),
                "mape": self._metadata.get("performance", {}).get("mape"),
            }
        }

        return AgentResult(
            agent_name=self.name,
            status=AgentStatus.SUCCESS,
            data={"estimation": result_data},
            metadata={"model": self._metadata.get("model_type", "RandomForest")},
        )