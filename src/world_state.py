"""
World State Representation for Editable World Model
Phase 2: Structured World State Implementation

This module defines the core data structures for representing the world state
in an explicit, editable format.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple, Any, Set
from enum import Enum, auto
import numpy as np
import json
from copy import deepcopy


class RelationType(Enum):
    """Types of spatial relations between objects."""
    ON = "on"
    IN = "in"
    NEXT_TO = "next_to"
    UNDER = "under"
    ABOVE = "above"
    LEFT_OF = "left_of"
    RIGHT_OF = "right_of"
    IN_FRONT_OF = "in_front_of"
    BEHIND = "behind"
    SUPPORTED_BY = "supported_by"
    CONTAINING = "containing"
    ATTACHED_TO = "attached_to"


class ObjectStateType(Enum):
    """Possible states for manipulable objects."""
    STATIC = "static"
    GRASPED = "grasped"
    OPEN = "open"
    CLOSED = "closed"
    PARTIALLY_OPEN = "partially_open"
    PLACED = "placed"
    IN_MOTION = "in_motion"


@dataclass
class Pose:
    """3D pose representation (SE3)."""
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    orientation: np.ndarray = field(default_factory=lambda: np.array([0., 0., 0., 1.]))  # quaternion (x, y, z, w)

    def __post_init__(self):
        if isinstance(self.position, list):
            self.position = np.array(self.position, dtype=np.float32)
        if isinstance(self.orientation, list):
            self.orientation = np.array(self.orientation, dtype=np.float32)

    def to_dict(self) -> Dict[str, List[float]]:
        return {
            "position": self.position.tolist(),
            "orientation": self.orientation.tolist()
        }

    @classmethod
    def from_dict(cls, data: Dict[str, List[float]]) -> 'Pose':
        return cls(
            position=data["position"],
            orientation=data["orientation"]
        )

    def distance_to(self, other: 'Pose') -> float:
        """Calculate Euclidean distance to another pose."""
        return np.linalg.norm(self.position - other.position)

    def copy(self) -> 'Pose':
        return Pose(
            position=self.position.copy(),
            orientation=self.orientation.copy()
        )


@dataclass
class BBox3D:
    """3D bounding box representation."""
    min_bounds: np.ndarray = field(default_factory=lambda: np.zeros(3))
    max_bounds: np.ndarray = field(default_factory=lambda: np.ones(3))

    def __post_init__(self):
        if isinstance(self.min_bounds, list):
            self.min_bounds = np.array(self.min_bounds, dtype=np.float32)
        if isinstance(self.max_bounds, list):
            self.max_bounds = np.array(self.max_bounds, dtype=np.float32)

    @property
    def center(self) -> np.ndarray:
        return (self.min_bounds + self.max_bounds) / 2

    @property
    def size(self) -> np.ndarray:
        return self.max_bounds - self.min_bounds

    @property
    def volume(self) -> float:
        return float(np.prod(self.size))

    def contains_point(self, point: np.ndarray) -> bool:
        """Check if point is inside the bounding box."""
        return np.all(point >= self.min_bounds) and np.all(point <= self.max_bounds)

    def intersects(self, other: 'BBox3D') -> bool:
        """Check if this bbox intersects with another."""
        return np.all(self.max_bounds >= other.min_bounds) and \
               np.all(self.min_bounds <= other.max_bounds)

    def to_dict(self) -> Dict[str, List[float]]:
        return {
            "min_bounds": self.min_bounds.tolist(),
            "max_bounds": self.max_bounds.tolist()
        }

    @classmethod
    def from_dict(cls, data: Dict[str, List[float]]) -> 'BBox3D':
        return cls(
            min_bounds=data["min_bounds"],
            max_bounds=data["max_bounds"]
        )


@dataclass
class PhysicalAttributes:
    """Physical properties of an object."""
    mass: float = 1.0  # kg
    friction: float = 0.5
    restitution: float = 0.1  # bounciness
    density: Optional[float] = None
    is_static: bool = False
    is_graspable: bool = True
    is_articulated: bool = False
    custom_properties: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mass": self.mass,
            "friction": self.friction,
            "restitution": self.restitution,
            "density": self.density,
            "is_static": self.is_static,
            "is_graspable": self.is_graspable,
            "is_articulated": self.is_articulated,
            "custom_properties": self.custom_properties
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PhysicalAttributes':
        return cls(
            mass=data.get("mass", 1.0),
            friction=data.get("friction", 0.5),
            restitution=data.get("restitution", 0.1),
            density=data.get("density"),
            is_static=data.get("is_static", False),
            is_graspable=data.get("is_graspable", True),
            is_articulated=data.get("is_articulated", False),
            custom_properties=data.get("custom_properties", {})
        )


@dataclass
class ObjectState:
    """
    Complete state representation for a single object.
    """
    id: str
    name: str
    object_type: str  # e.g., "cup", "drawer", "table"

    # Spatial properties
    pose: Pose = field(default_factory=Pose)
    bbox: BBox3D = field(default_factory=BBox3D)

    # Semantic state
    state: ObjectStateType = ObjectStateType.STATIC
    state_value: Optional[float] = None  # For partial states (e.g., openness 0.0-1.0)

    # Physical properties
    physics: PhysicalAttributes = field(default_factory=PhysicalAttributes)

    # Additional metadata
    parent_id: Optional[str] = None  # For objects inside/on other objects
    child_ids: List[str] = field(default_factory=list)
    semantic_tags: List[str] = field(default_factory=list)

    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other):
        if not isinstance(other, ObjectState):
            return False
        return self.id == other.id

    def copy(self) -> 'ObjectState':
        """Create a deep copy of this object state."""
        return ObjectState(
            id=self.id,
            name=self.name,
            object_type=self.object_type,
            pose=self.pose.copy(),
            bbox=BBox3D.from_dict(self.bbox.to_dict()),
            state=self.state,
            state_value=self.state_value,
            physics=PhysicalAttributes.from_dict(self.physics.to_dict()),
            parent_id=self.parent_id,
            child_ids=self.child_ids.copy(),
            semantic_tags=self.semantic_tags.copy()
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "object_type": self.object_type,
            "pose": self.pose.to_dict(),
            "bbox": self.bbox.to_dict(),
            "state": self.state.value,
            "state_value": self.state_value,
            "physics": self.physics.to_dict(),
            "parent_id": self.parent_id,
            "child_ids": self.child_ids,
            "semantic_tags": self.semantic_tags
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ObjectState':
        return cls(
            id=data["id"],
            name=data["name"],
            object_type=data["object_type"],
            pose=Pose.from_dict(data["pose"]),
            bbox=BBox3D.from_dict(data["bbox"]),
            state=ObjectStateType(data["state"]),
            state_value=data.get("state_value"),
            physics=PhysicalAttributes.from_dict(data.get("physics", {})),
            parent_id=data.get("parent_id"),
            child_ids=data.get("child_ids", []),
            semantic_tags=data.get("semantic_tags", [])
        )


@dataclass
class Relation:
    """
    Represents a spatial or functional relation between two objects.
    """
    type: RelationType
    subject_id: str
    object_id: str
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __hash__(self):
        return hash((self.type, self.subject_id, self.object_id))

    def __eq__(self, other):
        if not isinstance(other, Relation):
            return False
        return (self.type == other.type and
                self.subject_id == other.subject_id and
                self.object_id == other.object_id)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type.value,
            "subject_id": self.subject_id,
            "object_id": self.object_id,
            "confidence": self.confidence,
            "metadata": self.metadata
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Relation':
        return cls(
            type=RelationType(data["type"]),
            subject_id=data["subject_id"],
            object_id=data["object_id"],
            confidence=data.get("confidence", 1.0),
            metadata=data.get("metadata", {})
        )

    def inverse(self) -> Optional['Relation']:
        """Get the inverse relation if it exists."""
        inverse_map = {
            RelationType.ON: RelationType.SUPPORTED_BY,
            RelationType.SUPPORTED_BY: RelationType.ON,
            RelationType.ABOVE: RelationType.UNDER,
            RelationType.UNDER: RelationType.ABOVE,
            RelationType.LEFT_OF: RelationType.RIGHT_OF,
            RelationType.RIGHT_OF: RelationType.LEFT_OF,
            RelationType.IN_FRONT_OF: RelationType.BEHIND,
            RelationType.BEHIND: RelationType.IN_FRONT_OF,
            RelationType.CONTAINING: RelationType.IN,
            RelationType.IN: RelationType.CONTAINING,
        }
        if self.type in inverse_map:
            return Relation(
                type=inverse_map[self.type],
                subject_id=self.object_id,
                object_id=self.subject_id,
                confidence=self.confidence,
                metadata=self.metadata.copy()
            )
        return None


@dataclass
class RobotState:
    """State of the robot."""
    end_effector_pose: Pose = field(default_factory=Pose)
    joint_positions: np.ndarray = field(default_factory=lambda: np.zeros(7))
    gripper_state: float = 0.0  # 0.0 = open, 1.0 = closed
    is_grasping: bool = False
    grasped_object_id: Optional[str] = None

    def __post_init__(self):
        if isinstance(self.joint_positions, list):
            self.joint_positions = np.array(self.joint_positions, dtype=np.float32)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "end_effector_pose": self.end_effector_pose.to_dict(),
            "joint_positions": self.joint_positions.tolist(),
            "gripper_state": self.gripper_state,
            "is_grasping": self.is_grasping,
            "grasped_object_id": self.grasped_object_id
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'RobotState':
        return cls(
            end_effector_pose=Pose.from_dict(data["end_effector_pose"]),
            joint_positions=data["joint_positions"],
            gripper_state=data.get("gripper_state", 0.0),
            is_grasping=data.get("is_grasping", False),
            grasped_object_id=data.get("grasped_object_id")
        )


@dataclass
class WorldState:
    """
    Complete editable world state representation.

    This is the core data structure that represents the entire world
    in an explicit, structured format that can be edited.
    """
    timestamp: float = 0.0
    objects: Dict[str, ObjectState] = field(default_factory=dict)
    relations: List[Relation] = field(default_factory=list)
    robot_state: RobotState = field(default_factory=RobotState)

    # Scene metadata
    scene_name: Optional[str] = None
    frame_id: str = "world"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_object(self, obj_id: str) -> Optional[ObjectState]:
        """Get an object by ID."""
        return self.objects.get(obj_id)

    def add_object(self, obj: ObjectState) -> None:
        """Add an object to the world state."""
        self.objects[obj.id] = obj

    def remove_object(self, obj_id: str) -> Optional[ObjectState]:
        """Remove an object from the world state."""
        return self.objects.pop(obj_id, None)

    def update_object(self, obj_id: str, **kwargs) -> bool:
        """Update an object's properties."""
        if obj_id not in self.objects:
            return False
        obj = self.objects[obj_id]
        for key, value in kwargs.items():
            if hasattr(obj, key):
                setattr(obj, key, value)
        return True

    def add_relation(self, relation: Relation) -> None:
        """Add a relation to the world state."""
        # Remove existing relation of same type between same objects
        self.relations = [
            r for r in self.relations
            if not (r.type == relation.type and
                   r.subject_id == relation.subject_id and
                   r.object_id == relation.object_id)
        ]
        self.relations.append(relation)

        # Add inverse relation automatically for symmetric types
        inverse = relation.inverse()
        if inverse:
            self.relations.append(inverse)

    def remove_relation(self, relation: Relation) -> None:
        """Remove a relation from the world state."""
        self.relations = [r for r in self.relations if r != relation]

    def get_relations_involving(self, obj_id: str) -> List[Relation]:
        """Get all relations involving a specific object."""
        return [r for r in self.relations if r.subject_id == obj_id or r.object_id == obj_id]

    def get_objects_by_type(self, obj_type: str) -> List[ObjectState]:
        """Get all objects of a specific type."""
        return [obj for obj in self.objects.values() if obj.object_type == obj_type]

    def get_objects_by_state(self, state: ObjectStateType) -> List[ObjectState]:
        """Get all objects in a specific state."""
        return [obj for obj in self.objects.values() if obj.state == state]

    def compute_diff(self, other: Optional['WorldState']) -> Optional['WorldStateDiff']:
        """Compute the difference between this state and another."""
        if other is None:
            return None
        return WorldStateDiff.compute(self, other)

    def apply_diff(self, diff: 'WorldStateDiff') -> 'WorldState':
        """Apply a diff to this world state."""
        new_state = self.copy()

        # Apply object changes
        for obj_id, obj_change in diff.object_changes.items():
            if obj_change.change_type == ChangeType.ADDED:
                new_state.add_object(obj_change.new_state)
            elif obj_change.change_type == ChangeType.REMOVED:
                new_state.remove_object(obj_id)
            elif obj_change.change_type == ChangeType.MODIFIED:
                if obj_id in new_state.objects:
                    new_state.objects[obj_id] = obj_change.new_state

        # Apply relation changes
        for rel_change in diff.relation_changes:
            if rel_change.change_type == ChangeType.ADDED:
                new_state.add_relation(rel_change.new_relation)
            elif rel_change.change_type == ChangeType.REMOVED:
                new_state.remove_relation(rel_change.old_relation)

        return new_state

    def copy(self) -> 'WorldState':
        """Create a deep copy of this world state."""
        return WorldState(
            timestamp=self.timestamp,
            objects={obj_id: obj.copy() for obj_id, obj in self.objects.items()},
            relations=[Relation.from_dict(r.to_dict()) for r in self.relations],
            robot_state=RobotState.from_dict(self.robot_state.to_dict()),
            scene_name=self.scene_name,
            frame_id=self.frame_id,
            metadata=self.metadata.copy()
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "objects": {obj_id: obj.to_dict() for obj_id, obj in self.objects.items()},
            "relations": [r.to_dict() for r in self.relations],
            "robot_state": self.robot_state.to_dict(),
            "scene_name": self.scene_name,
            "frame_id": self.frame_id,
            "metadata": self.metadata
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'WorldState':
        return cls(
            timestamp=data.get("timestamp", 0.0),
            objects={obj_id: ObjectState.from_dict(obj_data)
                    for obj_id, obj_data in data.get("objects", {}).items()},
            relations=[Relation.from_dict(r_data) for r_data in data.get("relations", [])],
            robot_state=RobotState.from_dict(data.get("robot_state", {})),
            scene_name=data.get("scene_name"),
            frame_id=data.get("frame_id", "world"),
            metadata=data.get("metadata", {})
        )

    def save(self, filepath: str) -> None:
        """Save world state to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, filepath: str) -> 'WorldState':
        """Load world state from JSON file."""
        with open(filepath, 'r') as f:
            return cls.from_dict(json.load(f))


class ChangeType(Enum):
    """Types of changes in a diff."""
    ADDED = auto()
    REMOVED = auto()
    MODIFIED = auto()


@dataclass
class ObjectChange:
    """Represents a change to an object."""
    change_type: ChangeType
    old_state: Optional[ObjectState]
    new_state: Optional[ObjectState]
    changed_fields: List[str] = field(default_factory=list)


@dataclass
class RelationChange:
    """Represents a change to a relation."""
    change_type: ChangeType
    old_relation: Optional[Relation]
    new_relation: Optional[Relation]


@dataclass
class WorldStateDiff:
    """
    Represents the difference between two world states.

    This is useful for:
    - Tracking changes over time
    - Storing edits in memory
    - Communicating updates
    """
    timestamp_from: float
    timestamp_to: float
    object_changes: Dict[str, ObjectChange] = field(default_factory=dict)
    relation_changes: List[RelationChange] = field(default_factory=list)

    @classmethod
    def compute(cls, state_from: WorldState, state_to: WorldState) -> 'WorldStateDiff':
        """Compute the diff between two world states."""
        diff = cls(
            timestamp_from=state_from.timestamp,
            timestamp_to=state_to.timestamp
        )

        # Find object changes
        all_obj_ids = set(state_from.objects.keys()) | set(state_to.objects.keys())

        for obj_id in all_obj_ids:
            obj_from = state_from.objects.get(obj_id)
            obj_to = state_to.objects.get(obj_id)

            if obj_from is None and obj_to is not None:
                # Object added
                diff.object_changes[obj_id] = ObjectChange(
                    change_type=ChangeType.ADDED,
                    old_state=None,
                    new_state=obj_to
                )
            elif obj_from is not None and obj_to is None:
                # Object removed
                diff.object_changes[obj_id] = ObjectChange(
                    change_type=ChangeType.REMOVED,
                    old_state=obj_from,
                    new_state=None
                )
            elif obj_from is not None and obj_to is not None:
                # Check for modifications
                changed_fields = []
                for field_name in ['pose', 'state', 'state_value', 'physics', 'parent_id']:
                    old_val = getattr(obj_from, field_name)
                    new_val = getattr(obj_to, field_name)
                    if isinstance(old_val, np.ndarray):
                        if not np.array_equal(old_val, new_val):
                            changed_fields.append(field_name)
                    elif isinstance(old_val, Pose):
                        # Compare Pose objects by their values
                        if not (np.array_equal(old_val.position, new_val.position) and
                                np.array_equal(old_val.orientation, new_val.orientation)):
                            changed_fields.append(field_name)
                    elif isinstance(old_val, PhysicalAttributes):
                        # Compare PhysicalAttributes by their dict representation
                        if old_val.to_dict() != new_val.to_dict():
                            changed_fields.append(field_name)
                    elif old_val != new_val:
                        changed_fields.append(field_name)

                if changed_fields:
                    diff.object_changes[obj_id] = ObjectChange(
                        change_type=ChangeType.MODIFIED,
                        old_state=obj_from,
                        new_state=obj_to,
                        changed_fields=changed_fields
                    )

        # Find relation changes (simplified - just check for added/removed)
        old_relations = set(state_from.relations)
        new_relations = set(state_to.relations)

        for rel in new_relations - old_relations:
            diff.relation_changes.append(RelationChange(
                change_type=ChangeType.ADDED,
                old_relation=None,
                new_relation=rel
            ))

        for rel in old_relations - new_relations:
            diff.relation_changes.append(RelationChange(
                change_type=ChangeType.REMOVED,
                old_relation=rel,
                new_relation=None
            ))

        return diff

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp_from": self.timestamp_from,
            "timestamp_to": self.timestamp_to,
            "object_changes": {
                obj_id: {
                    "change_type": ch.change_type.name,
                    "old_state": ch.old_state.to_dict() if ch.old_state else None,
                    "new_state": ch.new_state.to_dict() if ch.new_state else None,
                    "changed_fields": ch.changed_fields
                }
                for obj_id, ch in self.object_changes.items()
            },
            "relation_changes": [
                {
                    "change_type": rc.change_type.name,
                    "old_relation": rc.old_relation.to_dict() if rc.old_relation else None,
                    "new_relation": rc.new_relation.to_dict() if rc.new_relation else None
                }
                for rc in self.relation_changes
            ]
        }
