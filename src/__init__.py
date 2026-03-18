"""
Editable World Model for Planning

A research implementation of an editable world model for robotic manipulation planning.
Based on the paper "Embodied Tree of Thoughts" with extensions for explicit world model editing.
"""

__version__ = "0.1.0"
__author__ = "Research Team"

from .world_state import (
    WorldState,
    ObjectState,
    Relation,
    Pose,
    BBox3D,
    RobotState,
    RelationType,
    ObjectStateType,
    PhysicalAttributes,
    WorldStateDiff,
)

from .world_editor import (
    WorldEditor,
    FailureDetector,
    Edit,
    EditType,
    EditResult,
    ValidationResult,
)

from .memory import (
    EpisodicMemory,
    MemoryAugmentedEditor,
    Memory,
    MemoryType,
    StateEmbedder,
)

from .experiment import (
    ExperimentRunner,
    ExperimentResult,
    TrialResult,
    TaskConfig,
    MethodType,
    TaskType,
    EvaluationMetrics,
)

__all__ = [
    # World State
    "WorldState",
    "ObjectState",
    "Relation",
    "Pose",
    "BBox3D",
    "RobotState",
    "RelationType",
    "ObjectStateType",
    "PhysicalAttributes",
    "WorldStateDiff",
    # World Editor
    "WorldEditor",
    "FailureDetector",
    "Edit",
    "EditType",
    "EditResult",
    "ValidationResult",
    # Memory
    "EpisodicMemory",
    "MemoryAugmentedEditor",
    "Memory",
    "MemoryType",
    "StateEmbedder",
    # Experiment
    "ExperimentRunner",
    "ExperimentResult",
    "TrialResult",
    "TaskConfig",
    "MethodType",
    "TaskType",
    "EvaluationMetrics",
]
