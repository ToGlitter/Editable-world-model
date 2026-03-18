"""
World Editor for Editable World Model
Phase 3: Rule-based Editor Implementation

This module implements editing operations for world states with validation.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Callable
from enum import Enum, auto
import numpy as np
from copy import deepcopy

from world_state import (
    WorldState, ObjectState, Relation, Pose, BBox3D,
    RelationType, ObjectStateType, PhysicalAttributes,
    WorldStateDiff, ObjectChange, ChangeType
)


class EditType(Enum):
    """Types of world model edits."""
    EDIT_POSE = "edit_pose"           # Change object position/orientation
    EDIT_STATE = "edit_state"         # Change object semantic state
    EDIT_RELATION = "edit_relation"   # Change spatial relations
    EDIT_PHYSICS = "edit_physics"     # Change physical attributes
    ADD_OBJECT = "add_object"         # Add new object
    REMOVE_OBJECT = "remove_object"   # Remove object
    MERGE_OBJECTS = "merge_objects"   # Merge two objects


class ValidationResult(Enum):
    """Result of edit validation."""
    VALID = auto()
    INVALID_COLLISION = auto()
    INVALID_CONSTRAINT_VIOLATION = auto()
    INVALID_OUT_OF_BOUNDS = auto()
    INVALID_UNSUPPORTED = auto()
    WARNING_UNSTABLE = auto()


@dataclass
class Edit:
    """Represents a single edit operation."""
    edit_type: EditType
    target_id: Optional[str] = None  # Object ID or relation identifier
    parameters: Dict[str, Any] = field(default_factory=dict)
    reason: str = ""  # Why this edit was made
    source: str = "user"  # Who/what made this edit
    timestamp: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "edit_type": self.edit_type.value,
            "target_id": self.target_id,
            "parameters": self.parameters,
            "reason": self.reason,
            "source": self.source,
            "timestamp": self.timestamp
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Edit':
        return cls(
            edit_type=EditType(data["edit_type"]),
            target_id=data.get("target_id"),
            parameters=data.get("parameters", {}),
            reason=data.get("reason", ""),
            source=data.get("source", "user"),
            timestamp=data.get("timestamp", 0.0)
        )


@dataclass
class EditResult:
    """Result of applying an edit."""
    success: bool
    new_state: Optional[WorldState]
    validation_result: ValidationResult
    diff: Optional[WorldStateDiff]
    error_message: str = ""
    warnings: List[str] = field(default_factory=list)


class WorldEditor:
    """
    Editor for world states with validation and undo support.

    Implements the four core edit operations:
    - EDIT_POSE: Modify object pose
    - EDIT_STATE: Modify object state
    - EDIT_RELATION: Modify spatial relations
    - EDIT_PHYSICS: Modify physical attributes
    """

    def __init__(self, enable_validation: bool = True,
                 collision_threshold: float = 0.01,
                 workspace_bounds: Optional[BBox3D] = None):
        self.enable_validation = enable_validation
        self.collision_threshold = collision_threshold
        self.workspace_bounds = workspace_bounds or BBox3D(
            min_bounds=np.array([-2.0, -2.0, 0.0]),
            max_bounds=np.array([2.0, 2.0, 2.0])
        )

        # History for undo/redo
        self.history: List[Tuple[WorldState, Edit]] = []
        self.history_index: int = -1
        self.max_history: int = 50

        # Validation rules
        self.validation_rules: List[Callable[[WorldState, Edit], Tuple[bool, str]]] = []
        self._setup_default_rules()

    def _setup_default_rules(self) -> None:
        """Setup default validation rules."""
        self.validation_rules = [
            self._check_object_exists,
            self._check_workspace_bounds,
            self._check_collision,
            self._check_grasp_consistency,
        ]

    def edit_pose(self, world_state: WorldState, obj_id: str,
                  new_pose: Pose, relative: bool = False,
                  reason: str = "") -> EditResult:
        """
        Edit an object's pose (position and orientation).

        Args:
            world_state: Current world state
            obj_id: Object ID to edit
            new_pose: New pose (or relative offset if relative=True)
            relative: If True, new_pose is applied as an offset
            reason: Explanation for this edit

        Returns:
            EditResult with new state or error
        """
        edit = Edit(
            edit_type=EditType.EDIT_POSE,
            target_id=obj_id,
            parameters={"new_pose": new_pose.to_dict(), "relative": relative},
            reason=reason
        )

        return self.apply_edit(world_state, edit)

    def edit_state(self, world_state: WorldState, obj_id: str,
                   new_state: ObjectStateType, state_value: Optional[float] = None,
                   reason: str = "") -> EditResult:
        """
        Edit an object's semantic state.

        Args:
            world_state: Current world state
            obj_id: Object ID to edit
            new_state: New semantic state
            state_value: Optional continuous state value (e.g., openness 0-1)
            reason: Explanation for this edit

        Returns:
            EditResult with new state or error
        """
        edit = Edit(
            edit_type=EditType.EDIT_STATE,
            target_id=obj_id,
            parameters={"new_state": new_state.value, "state_value": state_value},
            reason=reason
        )

        return self.apply_edit(world_state, edit)

    def edit_relation(self, world_state: WorldState,
                      old_relation: Optional[Relation],
                      new_relation: Optional[Relation],
                      reason: str = "") -> EditResult:
        """
        Edit spatial relations between objects.

        Can add, remove, or modify relations.

        Args:
            world_state: Current world state
            old_relation: Relation to remove (None to only add)
            new_relation: Relation to add (None to only remove)
            reason: Explanation for this edit

        Returns:
            EditResult with new state or error
        """
        edit = Edit(
            edit_type=EditType.EDIT_RELATION,
            parameters={
                "old_relation": old_relation.to_dict() if old_relation else None,
                "new_relation": new_relation.to_dict() if new_relation else None
            },
            reason=reason
        )

        return self.apply_edit(world_state, edit)

    def edit_physics(self, world_state: WorldState, obj_id: str,
                     attribute: str, value: Any, reason: str = "") -> EditResult:
        """
        Edit an object's physical attributes.

        Args:
            world_state: Current world state
            obj_id: Object ID to edit
            attribute: Attribute name (e.g., "mass", "friction", "is_static")
            value: New value for the attribute
            reason: Explanation for this edit

        Returns:
            EditResult with new state or error
        """
        edit = Edit(
            edit_type=EditType.EDIT_PHYSICS,
            target_id=obj_id,
            parameters={"attribute": attribute, "value": value},
            reason=reason
        )

        return self.apply_edit(world_state, edit)

    def add_object(self, world_state: WorldState, obj: ObjectState,
                   reason: str = "") -> EditResult:
        """
        Add a new object to the world.

        Args:
            world_state: Current world state
            obj: Object to add
            reason: Explanation for this edit

        Returns:
            EditResult with new state or error
        """
        edit = Edit(
            edit_type=EditType.ADD_OBJECT,
            target_id=obj.id,
            parameters={"object": obj.to_dict()},
            reason=reason
        )

        return self.apply_edit(world_state, edit)

    def remove_object(self, world_state: WorldState, obj_id: str,
                      reason: str = "") -> EditResult:
        """
        Remove an object from the world.

        Args:
            world_state: Current world state
            obj_id: Object ID to remove
            reason: Explanation for this edit

        Returns:
            EditResult with new state or error
        """
        edit = Edit(
            edit_type=EditType.REMOVE_OBJECT,
            target_id=obj_id,
            reason=reason
        )

        return self.apply_edit(world_state, edit)

    def apply_edit(self, world_state: WorldState, edit: Edit) -> EditResult:
        """
        Apply an edit to the world state with validation.

        Args:
            world_state: Current world state
            edit: Edit to apply

        Returns:
            EditResult with success status and new state
        """
        # Validate edit
        if self.enable_validation:
            is_valid, error_msg = self._validate_edit(world_state, edit)
            if not is_valid:
                return EditResult(
                    success=False,
                    new_state=None,
                    validation_result=ValidationResult.INVALID_CONSTRAINT_VIOLATION,
                    diff=None,
                    error_message=error_msg
                )

        # Create new state by copying
        new_state = world_state.copy()

        # Apply the edit based on type
        try:
            if edit.edit_type == EditType.EDIT_POSE:
                self._apply_edit_pose(new_state, edit)
            elif edit.edit_type == EditType.EDIT_STATE:
                self._apply_edit_state(new_state, edit)
            elif edit.edit_type == EditType.EDIT_RELATION:
                self._apply_edit_relation(new_state, edit)
            elif edit.edit_type == EditType.EDIT_PHYSICS:
                self._apply_edit_physics(new_state, edit)
            elif edit.edit_type == EditType.ADD_OBJECT:
                self._apply_add_object(new_state, edit)
            elif edit.edit_type == EditType.REMOVE_OBJECT:
                self._apply_remove_object(new_state, edit)
            else:
                return EditResult(
                    success=False,
                    new_state=None,
                    validation_result=ValidationResult.INVALID_UNSUPPORTED,
                    diff=None,
                    error_message=f"Unsupported edit type: {edit.edit_type}"
                )

            # Compute diff
            diff = world_state.compute_diff(new_state)

            # Add to history
            self._add_to_history(world_state, edit)

            return EditResult(
                success=True,
                new_state=new_state,
                validation_result=ValidationResult.VALID,
                diff=diff
            )

        except Exception as e:
            return EditResult(
                success=False,
                new_state=None,
                validation_result=ValidationResult.INVALID_CONSTRAINT_VIOLATION,
                diff=None,
                error_message=str(e)
            )

    def _apply_edit_pose(self, state: WorldState, edit: Edit) -> None:
        """Apply pose edit."""
        obj_id = edit.target_id
        params = edit.parameters
        obj = state.objects[obj_id]

        new_pose = Pose.from_dict(params["new_pose"])
        relative = params.get("relative", False)

        if relative:
            # Apply as offset
            obj.pose.position += new_pose.position
            # Quaternion multiplication for relative rotation
            q1 = obj.pose.orientation
            q2 = new_pose.orientation
            obj.pose.orientation = np.array([
                q1[3]*q2[0] + q1[0]*q2[3] + q1[1]*q2[2] - q1[2]*q2[1],
                q1[3]*q2[1] - q1[0]*q2[2] + q1[1]*q2[3] + q1[2]*q2[0],
                q1[3]*q2[2] + q1[0]*q2[1] - q1[1]*q2[0] + q1[2]*q2[3],
                q1[3]*q2[3] - q1[0]*q2[0] - q1[1]*q2[1] - q1[2]*q2[2]
            ])
        else:
            obj.pose = new_pose

    def _apply_edit_state(self, state: WorldState, edit: Edit) -> None:
        """Apply state edit."""
        obj_id = edit.target_id
        params = edit.parameters
        obj = state.objects[obj_id]

        obj.state = ObjectStateType(params["new_state"])
        if params.get("state_value") is not None:
            obj.state_value = params["state_value"]

    def _apply_edit_relation(self, state: WorldState, edit: Edit) -> None:
        """Apply relation edit."""
        params = edit.parameters

        # Remove old relation if specified
        if params.get("old_relation"):
            old_rel = Relation.from_dict(params["old_relation"])
            state.remove_relation(old_rel)

        # Add new relation if specified
        if params.get("new_relation"):
            new_rel = Relation.from_dict(params["new_relation"])
            state.add_relation(new_rel)

    def _apply_edit_physics(self, state: WorldState, edit: Edit) -> None:
        """Apply physics attribute edit."""
        obj_id = edit.target_id
        params = edit.parameters
        obj = state.objects[obj_id]

        attribute = params["attribute"]
        value = params["value"]

        if hasattr(obj.physics, attribute):
            setattr(obj.physics, attribute, value)
        elif attribute in obj.physics.custom_properties:
            obj.physics.custom_properties[attribute] = value
        else:
            raise ValueError(f"Unknown physics attribute: {attribute}")

    def _apply_add_object(self, state: WorldState, edit: Edit) -> None:
        """Apply object addition."""
        params = edit.parameters
        obj = ObjectState.from_dict(params["object"])
        state.add_object(obj)

    def _apply_remove_object(self, state: WorldState, edit: Edit) -> None:
        """Apply object removal."""
        obj_id = edit.target_id
        state.remove_object(obj_id)

        # Also remove any relations involving this object
        state.relations = [r for r in state.relations
                          if r.subject_id != obj_id and r.object_id != obj_id]

    def _validate_edit(self, state: WorldState, edit: Edit) -> Tuple[bool, str]:
        """Validate an edit using registered rules."""
        for rule in self.validation_rules:
            is_valid, error_msg = rule(state, edit)
            if not is_valid:
                return False, error_msg
        return True, ""

    def _check_object_exists(self, state: WorldState, edit: Edit) -> Tuple[bool, str]:
        """Check if target object exists."""
        if edit.target_id and edit.target_id not in state.objects:
            if edit.edit_type != EditType.ADD_OBJECT:
                return False, f"Object {edit.target_id} does not exist"
        return True, ""

    def _check_workspace_bounds(self, state: WorldState, edit: Edit) -> Tuple[bool, str]:
        """Check if edit keeps objects within workspace bounds."""
        if edit.edit_type == EditType.EDIT_POSE:
            obj_id = edit.target_id
            params = edit.parameters
            new_pose = Pose.from_dict(params["new_pose"])

            # Get object bbox
            obj = state.objects.get(obj_id)
            if obj:
                # Check if center is within bounds
                if not self.workspace_bounds.contains_point(new_pose.position):
                    return False, f"New pose for {obj_id} is outside workspace bounds"

        return True, ""

    def _check_collision(self, state: WorldState, edit: Edit) -> Tuple[bool, str]:
        """Check for collisions after pose edit."""
        if edit.edit_type != EditType.EDIT_POSE:
            return True, ""

        obj_id = edit.target_id
        params = edit.parameters
        new_pose = Pose.from_dict(params["new_pose"])

        obj = state.objects[obj_id]

        # Create temporary bbox at new position
        temp_center = new_pose.position
        half_size = obj.bbox.size / 2

        temp_bbox = BBox3D(
            min_bounds=temp_center - half_size,
            max_bounds=temp_center + half_size
        )

        # Check against all other objects
        for other_id, other_obj in state.objects.items():
            if other_id == obj_id:
                continue
            if other_obj.physics.is_static:
                # Check for collision with static objects
                if temp_bbox.intersects(other_obj.bbox):
                    return False, f"Edit would cause collision with {other_id}"

        return True, ""

    def _check_grasp_consistency(self, state: WorldState, edit: Edit) -> Tuple[bool, str]:
        """Check if grasp-related edits are consistent."""
        if edit.edit_type == EditType.EDIT_STATE:
            obj_id = edit.target_id
            params = edit.parameters
            new_state = ObjectStateType(params["new_state"])

            obj = state.objects[obj_id]

            # If marking as grasped, check if robot is actually grasping
            if new_state == ObjectStateType.GRASPED:
                if not state.robot_state.is_grasping:
                    return False, f"Cannot set {obj_id} as grasped: robot is not grasping"

            # If marking as placed, ensure it's not still marked as grasped
            if new_state == ObjectStateType.PLACED and obj.state == ObjectStateType.GRASPED:
                if state.robot_state.grasped_object_id == obj_id:
                    return False, f"Cannot place {obj_id}: robot is still grasping it"

        return True, ""

    def _add_to_history(self, state: WorldState, edit: Edit) -> None:
        """Add edit to history for undo support."""
        # Remove any future history if we're not at the end
        if self.history_index < len(self.history) - 1:
            self.history = self.history[:self.history_index + 1]

        # Add to history
        self.history.append((state.copy(), edit))

        # Trim history if too long
        if len(self.history) > self.max_history:
            self.history.pop(0)
        else:
            self.history_index += 1

    def undo(self) -> Optional[WorldState]:
        """Undo the last edit."""
        if self.history_index >= 0:
            state, _ = self.history[self.history_index]
            self.history_index -= 1
            return state.copy()
        return None

    def redo(self) -> Optional[WorldState]:
        """Redo the last undone edit."""
        if self.history_index < len(self.history) - 1:
            self.history_index += 1
            state, _ = self.history[self.history_index]
            return state.copy()
        return None

    def get_history(self) -> List[Edit]:
        """Get list of all edits in history."""
        return [edit for _, edit in self.history]

    def batch_edit(self, world_state: WorldState, edits: List[Edit],
                   validate_individually: bool = True) -> EditResult:
        """
        Apply multiple edits as a batch.

        Args:
            world_state: Initial world state
            edits: List of edits to apply
            validate_individually: If True, validate each edit separately

        Returns:
            EditResult with final state
        """
        current_state = world_state
        applied_edits = []

        for edit in edits:
            result = self.apply_edit(current_state, edit)

            if not result.success:
                # Rollback if any edit fails
                return EditResult(
                    success=False,
                    new_state=None,
                    validation_result=result.validation_result,
                    diff=None,
                    error_message=f"Batch edit failed at edit {len(applied_edits)}: {result.error_message}"
                )

            current_state = result.new_state
            applied_edits.append(edit)

        # Compute overall diff
        overall_diff = world_state.compute_diff(current_state)

        return EditResult(
            success=True,
            new_state=current_state,
            validation_result=ValidationResult.VALID,
            diff=overall_diff
        )


class FailureDetector:
    """
    Detects failures by comparing predicted and actual world states.

    This is used to trigger the edit process when the world model
    prediction doesn't match reality.
    """

    def __init__(self,
                 position_threshold: float = 0.05,  # 5cm
                 orientation_threshold: float = 0.1,  # radians
                 state_change_threshold: float = 0.01):
        self.position_threshold = position_threshold
        self.orientation_threshold = orientation_threshold
        self.state_change_threshold = state_change_threshold

    def detect_failure(self, predicted_state: WorldState,
                       actual_state: WorldState) -> Dict[str, Any]:
        """
        Detect discrepancies between predicted and actual states.

        Returns:
            Dictionary with failure information:
            {
                "has_failure": bool,
                "failed_objects": List[str],
                "failure_type": str,
                "discrepancies": List[Dict]
            }
        """
        discrepancies = []
        failed_objects = []

        # Check all objects in both states
        all_obj_ids = set(predicted_state.objects.keys()) | set(actual_state.objects.keys())

        for obj_id in all_obj_ids:
            pred_obj = predicted_state.objects.get(obj_id)
            actual_obj = actual_state.objects.get(obj_id)

            if pred_obj is None and actual_obj is not None:
                # Object appeared that wasn't predicted
                discrepancies.append({
                    "type": "unexpected_object",
                    "object_id": obj_id,
                    "details": "Object appeared that wasn't in prediction"
                })
                failed_objects.append(obj_id)

            elif pred_obj is not None and actual_obj is None:
                # Object missing that was predicted
                discrepancies.append({
                    "type": "missing_object",
                    "object_id": obj_id,
                    "details": "Object disappeared from prediction"
                })
                failed_objects.append(obj_id)

            else:
                # Both exist, check for discrepancies
                obj_disc = self._check_object_discrepancy(pred_obj, actual_obj)
                if obj_disc:
                    discrepancies.append(obj_disc)
                    failed_objects.append(obj_id)

        # Check for relation discrepancies
        relation_disc = self._check_relation_discrepancies(predicted_state, actual_state)
        discrepancies.extend(relation_disc)

        return {
            "has_failure": len(discrepancies) > 0,
            "failed_objects": failed_objects,
            "failure_type": self._classify_failure_type(discrepancies),
            "discrepancies": discrepancies
        }

    def _check_object_discrepancy(self, pred: ObjectState,
                                   actual: ObjectState) -> Optional[Dict]:
        """Check for discrepancies in a single object."""
        issues = []

        # Check position
        pos_diff = np.linalg.norm(pred.pose.position - actual.pose.position)
        if pos_diff > self.position_threshold:
            issues.append({
                "aspect": "position",
                "predicted": pred.pose.position.tolist(),
                "actual": actual.pose.position.tolist(),
                "difference": pos_diff
            })

        # Check orientation (simplified - just check angle difference)
        # For quaternions, we'd want proper quaternion distance
        orient_diff = np.linalg.norm(pred.pose.orientation - actual.pose.orientation)
        if orient_diff > self.orientation_threshold:
            issues.append({
                "aspect": "orientation",
                "predicted": pred.pose.orientation.tolist(),
                "actual": actual.pose.orientation.tolist(),
                "difference": orient_diff
            })

        # Check semantic state
        if pred.state != actual.state:
            issues.append({
                "aspect": "state",
                "predicted": pred.state.value,
                "actual": actual.state.value
            })

        if issues:
            return {
                "type": "object_mismatch",
                "object_id": pred.id,
                "object_name": pred.name,
                "issues": issues
            }

        return None

    def _check_relation_discrepancies(self, pred_state: WorldState,
                                       actual_state: WorldState) -> List[Dict]:
        """Check for relation discrepancies."""
        discrepancies = []

        pred_relations = set(pred_state.relations)
        actual_relations = set(actual_state.relations)

        # Find missing relations
        for rel in pred_relations - actual_relations:
            discrepancies.append({
                "type": "missing_relation",
                "relation": rel.to_dict(),
                "details": f"Relation {rel.type.value} from {rel.subject_id} to {rel.object_id} not in actual state"
            })

        # Find unexpected relations
        for rel in actual_relations - pred_relations:
            discrepancies.append({
                "type": "unexpected_relation",
                "relation": rel.to_dict(),
                "details": f"Unexpected relation {rel.type.value} from {rel.subject_id} to {rel.object_id}"
            })

        return discrepancies

    def _classify_failure_type(self, discrepancies: List[Dict]) -> str:
        """Classify the type of failure."""
        if not discrepancies:
            return "none"

        types = set(d["type"] for d in discrepancies)

        if "unexpected_object" in types or "missing_object" in types:
            return "world_model_inconsistency"

        if "object_mismatch" in types:
            return "prediction_error"

        if "missing_relation" in types or "unexpected_relation" in types:
            return "relation_error"

        return "unknown"

    def suggest_edit(self, predicted_state: WorldState,
                     actual_state: WorldState,
                     failure_info: Dict[str, Any]) -> List[Edit]:
        """
        Suggest edits to fix the world model based on failure detection.

        This is the key function that bridges failure detection to editing.
        """
        suggested_edits = []

        for disc in failure_info["discrepancies"]:
            if disc["type"] == "object_mismatch":
                obj_id = disc["object_id"]
                actual_obj = actual_state.objects[obj_id]

                for issue in disc["issues"]:
                    if issue["aspect"] == "position":
                        suggested_edits.append(Edit(
                            edit_type=EditType.EDIT_POSE,
                            target_id=obj_id,
                            parameters={
                                "new_pose": actual_obj.pose.to_dict(),
                                "relative": False
                            },
                            reason=f"Correct pose mismatch detected: {issue['difference']:.4f}m difference"
                        ))

                    elif issue["aspect"] == "state":
                        suggested_edits.append(Edit(
                            edit_type=EditType.EDIT_STATE,
                            target_id=obj_id,
                            parameters={
                                "new_state": actual_obj.state.value,
                                "state_value": actual_obj.state_value
                            },
                            reason=f"Correct state mismatch: predicted {issue['predicted']}, actual {issue['actual']}"
                        ))

            elif disc["type"] == "missing_relation":
                rel = Relation.from_dict(disc["relation"])
                suggested_edits.append(Edit(
                    edit_type=EditType.EDIT_RELATION,
                    parameters={
                        "old_relation": None,
                        "new_relation": rel.to_dict()
                    },
                    reason="Add missing relation detected in actual state"
                ))

        return suggested_edits
