"""
QA Validation Agent
Validates predicted cost for anomalies and business-rule violations
"""

from typing import Any, Dict
from agents.base_agent import BaseAgent, AgentResult, AgentStatus

# Business rules
MIN_COST_PER_PREMISE = 200          # £
MAX_COST_PER_PREMISE = 15_000       # £
MIN_COST_PER_KM = 10_000            # £
MAX_COST_PER_KM = 500_000           # £
MIN_ABSOLUTE_COST = 5_000           # £
MAX_ABSOLUTE_COST = 25_000_000      # £
CONFIDENCE_BAND_WARN_RATIO = 0.5    # warn if CI band > 50% of predicted


class QAValidationAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="QAValidationAgent",
            description="Validates cost prediction for anomalies and business-rule violations"
        )

    def _execute(self, context: Dict[str, Any]) -> AgentResult:
        estimation = context.get("estimation", {})
        processed = context.get("processed_input", {})
        errors, warnings, flags = [], [], []

        total = estimation.get("predicted_total_cost", 0)
        ci_low = estimation.get("confidence_low", 0)
        ci_high = estimation.get("confidence_high", total)
        cost_per_premise = estimation.get("cost_per_premise", 0)
        cost_per_km = estimation.get("cost_per_km", 0)

        # --- Absolute cost range ---
        if total < MIN_ABSOLUTE_COST:
            errors.append(f"Predicted cost £{total:,.0f} below minimum threshold £{MIN_ABSOLUTE_COST:,.0f}")
        if total > MAX_ABSOLUTE_COST:
            errors.append(f"Predicted cost £{total:,.0f} exceeds maximum threshold £{MAX_ABSOLUTE_COST:,.0f}")

        # --- Per-premise cost ---
        if cost_per_premise < MIN_COST_PER_PREMISE:
            warnings.append(f"Cost per premise £{cost_per_premise:,.0f} is unusually low")
            flags.append("LOW_COST_PER_PREMISE")
        if cost_per_premise > MAX_COST_PER_PREMISE:
            warnings.append(f"Cost per premise £{cost_per_premise:,.0f} is unusually high")
            flags.append("HIGH_COST_PER_PREMISE")

        # --- Per-km cost ---
        if cost_per_km < MIN_COST_PER_KM:
            warnings.append(f"Cost per km £{cost_per_km:,.0f} is unusually low")
            flags.append("LOW_COST_PER_KM")
        if cost_per_km > MAX_COST_PER_KM:
            warnings.append(f"Cost per km £{cost_per_km:,.0f} is unusually high")
            flags.append("HIGH_COST_PER_KM")

        # --- Confidence interval width ---
        ci_band = ci_high - ci_low
        if total > 0 and (ci_band / total) > CONFIDENCE_BAND_WARN_RATIO:
            warnings.append(
                f"Wide confidence interval: £{ci_low:,.0f}–£{ci_high:,.0f} "
                f"({100*ci_band/total:.0f}% of predicted). Consider verifying inputs."
            )
            flags.append("WIDE_CI")

        # --- Duct available sanity ---
        if processed.get("duct_available") and processed.get("trenching_type") == "Open-Cut":
            warnings.append("Duct is available but trenching is Open-Cut — consider Existing-Duct")
            flags.append("DUCT_AVAILABLE_OPEN_CUT")

        # --- Rock terrain high-cost check ---
        if processed.get("terrain") == "Rock" and "HIGH_COST_PER_KM" not in flags:
            if cost_per_km < 80_000:
                warnings.append("Rock terrain usually has higher civil costs — verify trenching assumptions")

        qa_status = "PASS" if not errors else "FAIL"
        confidence_score = max(0, 100 - len(warnings) * 10 - len(errors) * 25)

        return AgentResult(
            agent_name=self.name,
            status=AgentStatus.SUCCESS if not errors else AgentStatus.FAILED,
            data={
                "qa_status": qa_status,
                "confidence_score": confidence_score,
                "flags": flags,
                "validation_summary": {
                    "total_cost": total,
                    "cost_per_premise": cost_per_premise,
                    "cost_per_km": cost_per_km,
                    "ci_band_pct": round(100 * (ci_high - ci_low) / total, 1) if total else 0,
                }
            },
            errors=errors,
            warnings=warnings,
            metadata={"flags_count": len(flags)},
        )