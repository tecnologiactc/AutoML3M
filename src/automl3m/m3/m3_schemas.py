from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal


Module3Status = Literal["SUCCESS", "FAILED"]
Module3Variant = Literal[
    "M3_A_deterministic_baseline",
    "M3_B_llm_autogluon_summary",
    "M3_C_llm_xai_summary",
    "M3_D_llm_two_stage_report",
    "M3_E_llm_with_fact_checks",
    "M3_F_guardrail_revision",
    "M3_F_mlflow_tracked_full",
]


@dataclass
class Module3Case:
    case_id: str
    query_id: str
    input_type: str
    audience: str
    input_artifact_path: str
    xai_artifact_path: str = ""
    reference_report_path: str = ""
    evaluation_targets_path: str = ""
    expected_facts: List[str] = field(default_factory=list)
    forbidden_claims: List[str] = field(default_factory=list)
    required_sections: List[str] = field(
        default_factory=lambda: ["result", "xai", "limitations", "recommendations"]
    )
    autogluon_text: str = ""
    xai_text: str = ""
    reference_text: str = ""
    evaluation_targets: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Module3ValidationIssue:
    stage: str
    error_type: str
    message: str
    loc: str
    rule_id: str


@dataclass
class Module3Output:
    variant_id: str
    status: Module3Status
    case_id: str
    autogluon_summary: str = ""
    xai_summary: str = ""
    final_report: str = ""
    fact_check: Dict[str, Any] = field(default_factory=dict)
    deterministic_evaluation: Dict[str, Any] = field(default_factory=dict)
    judge_scores: Dict[str, float] = field(default_factory=dict)
    judge_rationale: str = ""
    metrics: Dict[str, float] = field(default_factory=dict)
    artifacts: Dict[str, Any] = field(default_factory=dict)
    trace: List[Dict[str, Any]] = field(default_factory=list)
    validation_issues: List[Module3ValidationIssue] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variant_id": self.variant_id,
            "status": self.status,
            "case_id": self.case_id,
            "autogluon_summary": self.autogluon_summary,
            "xai_summary": self.xai_summary,
            "final_report": self.final_report,
            "fact_check": self.fact_check,
            "deterministic_evaluation": self.deterministic_evaluation,
            "judge_scores": self.judge_scores,
            "judge_rationale": self.judge_rationale,
            "metrics": self.metrics,
            "artifacts": self.artifacts,
            "trace": self.trace,
            "validation_issues": [issue.__dict__ for issue in self.validation_issues],
        }


Module3State = Dict[str, Any]
