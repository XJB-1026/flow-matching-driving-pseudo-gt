"""Pseudo-GT generation, validation, persistence, and student adaptation."""

from src.pseudo_gt.contracts import (
    PSEUDO_GT_SCHEMA_VERSION,
    AdaptedScenario,
    EligibilityDecision,
    FeatureContract,
    TeacherCandidate,
    TeacherScene,
    ValidatedCandidate,
)
from src.pseudo_gt.scenario import CounterfactualEligibilityChecker, ToyScenarioAdapter
from src.pseudo_gt.teacher import CandidateGenerator, KinematicSearchTeacher
from src.pseudo_gt.student import StudentTrainingAdapter, StudentTrainingBatch
from src.pseudo_gt.validator import PseudoGTValidator, RewardAndConstraintSpec

__all__ = [
    "PSEUDO_GT_SCHEMA_VERSION",
    "AdaptedScenario",
    "CandidateGenerator",
    "CounterfactualEligibilityChecker",
    "EligibilityDecision",
    "FeatureContract",
    "KinematicSearchTeacher",
    "PseudoGTValidator",
    "RewardAndConstraintSpec",
    "StudentTrainingAdapter",
    "StudentTrainingBatch",
    "TeacherCandidate",
    "TeacherScene",
    "ToyScenarioAdapter",
    "ValidatedCandidate",
]
