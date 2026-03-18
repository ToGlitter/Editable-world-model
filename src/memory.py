"""
Episodic Memory System for Editable World Model
Phase 5: Memory-enhanced Editing

This module implements memory-based editing that learns from past corrections.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Callable
from enum import Enum
import numpy as np
import json
import hashlib
from datetime import datetime
from collections import defaultdict

from world_state import WorldState, WorldStateDiff, ObjectState
from world_editor import Edit, EditType, EditResult


class MemoryType(Enum):
    """Types of memories stored."""
    EDIT_EXPERIENCE = "edit_experience"  # Successful edit sequence
    FAILURE_PATTERN = "failure_pattern"  # Failure + correction pattern
    SUCCESSFUL_PLAN = "successful_plan"  # Complete successful plan
    WORLD_STATE = "world_state"          # Snapshot of world state


@dataclass
class Memory:
    """
    A single memory entry in the episodic memory.
    """
    # Required fields (no defaults)
    memory_type: MemoryType
    timestamp: float
    context_state: WorldState  # State before the event

    # Optional fields (with defaults)
    memory_id: str = ""
    resulting_state: Optional[WorldState] = None  # State after the event
    edit_sequence: List[Edit] = field(default_factory=list)  # Sequence of edits applied
    success: bool = True
    task_description: str = ""
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    state_embedding: Optional[np.ndarray] = None
    access_count: int = 0
    last_accessed: float = 0.0

    def __post_init__(self):
        if not self.memory_id:
            self.memory_id = self._generate_id()

    def _generate_id(self) -> str:
        """Generate unique memory ID."""
        content = f"{self.timestamp}_{self.task_description}_{len(self.edit_sequence)}"
        return hashlib.md5(content.encode()).hexdigest()[:12]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "memory_type": self.memory_type.value,
            "timestamp": self.timestamp,
            "context_state": self.context_state.to_dict(),
            "resulting_state": self.resulting_state.to_dict() if self.resulting_state else None,
            "edit_sequence": [e.to_dict() for e in self.edit_sequence],
            "success": self.success,
            "task_description": self.task_description,
            "tags": self.tags,
            "metadata": self.metadata,
            "access_count": self.access_count,
            "last_accessed": self.last_accessed
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Memory':
        return cls(
            memory_id=data["memory_id"],
            memory_type=MemoryType(data["memory_type"]),
            timestamp=data["timestamp"],
            context_state=WorldState.from_dict(data["context_state"]),
            resulting_state=WorldState.from_dict(data["resulting_state"]) if data.get("resulting_state") else None,
            edit_sequence=[Edit.from_dict(e) for e in data.get("edit_sequence", [])],
            success=data.get("success", True),
            task_description=data.get("task_description", ""),
            tags=data.get("tags", []),
            metadata=data.get("metadata", {}),
            access_count=data.get("access_count", 0),
            last_accessed=data.get("last_accessed", 0.0)
        )

    def access(self) -> None:
        """Mark memory as accessed."""
        self.access_count += 1
        self.last_accessed = datetime.now().timestamp()


@dataclass
class RetrievalResult:
    """Result of memory retrieval."""
    memory: Memory
    similarity_score: float
    match_details: Dict[str, Any] = field(default_factory=dict)


class StateEmbedder:
    """
    Creates embeddings for world states for similarity comparison.

    This enables efficient retrieval of similar past experiences.
    """

    def __init__(self, embedding_dim: int = 128):
        self.embedding_dim = embedding_dim
        self.feature_weights = {
            'object_count': 0.1,
            'object_positions': 1.0,
            'object_states': 0.5,
            'relations': 0.8,
            'spatial_distribution': 0.3
        }

    def embed(self, state: WorldState) -> np.ndarray:
        """
        Create a feature vector representing the world state.

        This is a simplified embedding - in practice, you might use:
        - Graph neural networks for relational encoding
        - Point cloud encoders for spatial features
        - Pre-trained vision models for visual features
        """
        features = []

        # 1. Object count feature (normalized)
        obj_count = len(state.objects)
        features.append(obj_count / 10.0)  # Normalize assuming max 10 objects

        # 2. Object position features (aggregate statistics)
        if state.objects:
            positions = [obj.pose.position for obj in state.objects.values()]
            positions_arr = np.array(positions)

            # Center of mass
            com = np.mean(positions_arr, axis=0)
            features.extend(com.tolist())

            # Spread (standard deviation)
            spread = np.std(positions_arr, axis=0)
            features.extend(spread.tolist())

            # Bounding box of all objects
            min_pos = np.min(positions_arr, axis=0)
            max_pos = np.max(positions_arr, axis=0)
            features.extend((max_pos - min_pos).tolist())
        else:
            features.extend([0.0] * 9)  # Pad with zeros

        # 3. Object type histogram
        type_counts = defaultdict(int)
        for obj in state.objects.values():
            type_counts[obj.object_type] += 1

        # Common object types (one-hot-ish encoding)
        common_types = ['container', 'tool', 'obstacle', 'target', 'surface', 'drawer']
        for obj_type in common_types:
            features.append(type_counts.get(obj_type, 0) / max(obj_count, 1))

        # 4. State distribution
        state_counts = defaultdict(int)
        for obj in state.objects.values():
            state_counts[obj.state.value] += 1

        common_states = ['static', 'grasped', 'open', 'closed', 'placed']
        for state_val in common_states:
            features.append(state_counts.get(state_val, 0) / max(obj_count, 1))

        # 5. Relation features
        rel_count = len(state.relations)
        features.append(rel_count / 20.0)  # Normalize assuming max 20 relations

        # Relation type distribution
        rel_type_counts = defaultdict(int)
        for rel in state.relations:
            rel_type_counts[rel.type.value] += 1

        common_relations = ['on', 'in', 'next_to', 'supported_by']
        for rel_type in common_relations:
            features.append(rel_type_counts.get(rel_type, 0) / max(rel_count, 1))

        # Pad or truncate to embedding_dim
        feature_arr = np.array(features, dtype=np.float32)

        if len(feature_arr) < self.embedding_dim:
            # Pad with zeros
            feature_arr = np.pad(feature_arr, (0, self.embedding_dim - len(feature_arr)))
        elif len(feature_arr) > self.embedding_dim:
            # Truncate
            feature_arr = feature_arr[:self.embedding_dim]

        # Normalize
        norm = np.linalg.norm(feature_arr)
        if norm > 0:
            feature_arr = feature_arr / norm

        return feature_arr

    def compute_similarity(self, state1: WorldState, state2: WorldState) -> float:
        """Compute cosine similarity between two states."""
        emb1 = self.embed(state1)
        emb2 = self.embed(state2)

        return float(np.dot(emb1, emb2))


class EpisodicMemory:
    """
    Episodic memory system for storing and retrieving past experiences.

    This enables the system to learn from past corrections and apply
    similar edits when encountering similar situations.
    """

    def __init__(self, embedding_dim: int = 128, use_vector_db: bool = False):
        self.memories: Dict[str, Memory] = {}
        self.embedding_dim = embedding_dim
        self.embedder = StateEmbedder(embedding_dim)

        # Memory indices for efficient retrieval
        self.type_index: Dict[MemoryType, List[str]] = defaultdict(list)
        self.tag_index: Dict[str, List[str]] = defaultdict(list)
        self.task_index: Dict[str, List[str]] = defaultdict(list)

        # State embeddings cache
        self._embeddings: Dict[str, np.ndarray] = {}

        # Statistics
        self.total_memories = 0
        self.successful_edits = 0
        self.failed_edits = 0

    def store(self, memory: Memory) -> str:
        """
        Store a memory in the episodic memory.

        Args:
            memory: Memory to store

        Returns:
            Memory ID
        """
        # Store memory
        self.memories[memory.memory_id] = memory

        # Update indices
        self.type_index[memory.memory_type].append(memory.memory_id)

        for tag in memory.tags:
            self.tag_index[tag].append(memory.memory_id)

        if memory.task_description:
            # Index by task keywords
            keywords = memory.task_description.lower().split()
            for kw in keywords:
                self.task_index[kw].append(memory.memory_id)

        # Compute and cache embedding
        self._embeddings[memory.memory_id] = self.embedder.embed(memory.context_state)

        # Update statistics
        self.total_memories += 1
        if memory.success and memory.edit_sequence:
            self.successful_edits += 1
        elif not memory.success:
            self.failed_edits += 1

        return memory.memory_id

    def retrieve(self, memory_id: str) -> Optional[Memory]:
        """Retrieve a memory by ID."""
        memory = self.memories.get(memory_id)
        if memory:
            memory.access()
        return memory

    def retrieve_similar(self, query_state: WorldState,
                         memory_type: Optional[MemoryType] = None,
                         k: int = 5,
                         min_similarity: float = 0.5) -> List[RetrievalResult]:
        """
        Retrieve k most similar memories based on state similarity.

        Args:
            query_state: State to compare against
            memory_type: Filter by memory type (optional)
            k: Number of results to return
            min_similarity: Minimum similarity threshold

        Returns:
            List of retrieval results sorted by similarity
        """
        query_embedding = self.embedder.embed(query_state)

        # Filter candidates by type if specified
        if memory_type:
            candidate_ids = self.type_index[memory_type]
        else:
            candidate_ids = list(self.memories.keys())

        # Compute similarities
        results = []
        for mem_id in candidate_ids:
            mem_embedding = self._embeddings.get(mem_id)
            if mem_embedding is not None:
                similarity = float(np.dot(query_embedding, mem_embedding))

                if similarity >= min_similarity:
                    memory = self.memories[mem_id]
                    results.append(RetrievalResult(
                        memory=memory,
                        similarity_score=similarity
                    ))

        # Sort by similarity and return top k
        results.sort(key=lambda x: x.similarity_score, reverse=True)

        # Mark as accessed
        for result in results[:k]:
            result.memory.access()

        return results[:k]

    def retrieve_by_tag(self, tag: str, k: int = 10) -> List[Memory]:
        """Retrieve memories by tag."""
        memory_ids = self.tag_index.get(tag, [])
        memories = [self.memories[mid] for mid in memory_ids if mid in self.memories]

        # Sort by recency
        memories.sort(key=lambda m: m.timestamp, reverse=True)

        for mem in memories[:k]:
            mem.access()

        return memories[:k]

    def retrieve_by_task(self, task_description: str, k: int = 5) -> List[Memory]:
        """
        Retrieve memories related to a task description.

        Uses keyword matching on task descriptions.
        """
        keywords = task_description.lower().split()

        # Score memories by keyword overlap
        memory_scores: Dict[str, int] = defaultdict(int)

        for kw in keywords:
            for mem_id in self.task_index.get(kw, []):
                memory_scores[mem_id] += 1

        # Sort by score
        sorted_memories = sorted(
            memory_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        results = []
        for mem_id, score in sorted_memories[:k]:
            memory = self.memories.get(mem_id)
            if memory:
                memory.access()
                results.append(memory)

        return results

    def retrieve_pattern(self, failure_type: str,
                         object_type: Optional[str] = None,
                         k: int = 5) -> List[Memory]:
        """
        Retrieve memories of failure patterns.

        Args:
            failure_type: Type of failure (e.g., "collision", "unreachable")
            object_type: Type of object involved (optional)
            k: Number of results
        """
        candidates = self.type_index[MemoryType.FAILURE_PATTERN]

        results = []
        for mem_id in candidates:
            memory = self.memories[mem_id]

            # Check if failure type matches
            if failure_type.lower() in memory.task_description.lower():
                # Check object type if specified
                if object_type:
                    obj_types = [obj.object_type for obj in memory.context_state.objects.values()]
                    if object_type in obj_types:
                        results.append(memory)
                else:
                    results.append(memory)

        # Sort by success and recency
        results.sort(key=lambda m: (m.success, m.timestamp), reverse=True)

        for mem in results[:k]:
            mem.access()

        return results[:k]

    def get_successful_edits(self, context_state: WorldState,
                            k: int = 3) -> List[List[Edit]]:
        """
        Get successful edit sequences from similar past contexts.

        This is the main interface for learning from experience.
        """
        results = self.retrieve_similar(
            context_state,
            memory_type=MemoryType.EDIT_EXPERIENCE,
            k=k,
            min_similarity=0.6
        )

        return [result.memory.edit_sequence for result in results
                if result.memory.success and result.memory.edit_sequence]

    def consolidate(self) -> None:
        """
        Consolidate memories by removing duplicates and outdated entries.
        """
        # Remove failed memories older than a threshold with low access count
        to_remove = []
        current_time = datetime.now().timestamp()

        for mem_id, memory in self.memories.items():
            age = current_time - memory.timestamp

            # Remove old, failed, unaccessed memories
            if not memory.success and age > 86400 * 7 and memory.access_count < 2:
                to_remove.append(mem_id)

        # Remove marked memories
        for mem_id in to_remove:
            self._remove_memory(mem_id)

    def _remove_memory(self, memory_id: str) -> None:
        """Remove a memory from all indices."""
        if memory_id not in self.memories:
            return

        memory = self.memories[memory_id]

        # Remove from type index
        if memory_id in self.type_index[memory.memory_type]:
            self.type_index[memory.memory_type].remove(memory_id)

        # Remove from tag index
        for tag in memory.tags:
            if memory_id in self.tag_index[tag]:
                self.tag_index[tag].remove(memory_id)

        # Remove from task index
        keywords = memory.task_description.lower().split()
        for kw in keywords:
            if memory_id in self.task_index.get(kw, []):
                self.task_index[kw].remove(memory_id)

        # Remove from main storage
        del self.memories[memory_id]

        # Remove embedding
        if memory_id in self._embeddings:
            del self._embeddings[memory_id]

    def get_statistics(self) -> Dict[str, Any]:
        """Get memory system statistics."""
        return {
            "total_memories": self.total_memories,
            "successful_edits": self.successful_edits,
            "failed_edits": self.failed_edits,
            "memory_types": {mt.value: len(mids) for mt, mids in self.type_index.items()},
            "unique_tags": len(self.tag_index),
            "avg_access_count": np.mean([m.access_count for m in self.memories.values()]) if self.memories else 0
        }

    def save(self, filepath: str) -> None:
        """Save memory system to file."""
        data = {
            "memories": {mid: mem.to_dict() for mid, mem in self.memories.items()},
            "statistics": self.get_statistics(),
            "embedding_dim": self.embedding_dim
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    def load(self, filepath: str) -> None:
        """Load memory system from file."""
        with open(filepath, 'r') as f:
            data = json.load(f)

        # Load memories
        for mem_id, mem_data in data.get("memories", {}).items():
            memory = Memory.from_dict(mem_data)
            self.store(memory)


class MemoryAugmentedEditor:
    """
    World editor augmented with episodic memory.

    This editor can suggest edits based on past successful experiences.
    """

    def __init__(self, base_editor, memory: Optional[EpisodicMemory] = None):
        self.editor = base_editor
        self.memory = memory or EpisodicMemory()

        # Statistics for learning
        self.edit_success_rate: Dict[EditType, Tuple[int, int]] = defaultdict(lambda: (0, 0))

    def suggest_edits(self, current_state: WorldState,
                     failure_info: Optional[Dict[str, Any]] = None,
                     task_description: str = "") -> List[Edit]:
        """
        Suggest edits based on memory of similar situations.

        Args:
            current_state: Current world state
            failure_info: Information about detected failure (optional)
            task_description: Description of the task

        Returns:
            List of suggested edits
        """
        suggestions = []

        # 1. Retrieve similar successful experiences
        similar_edits = self.memory.get_successful_edits(current_state, k=3)

        if similar_edits:
            # Adapt the most similar edit sequence
            # (In practice, you'd want more sophisticated adaptation)
            suggestions.extend(similar_edits[0])

        # 2. If failure info provided, look for failure patterns
        if failure_info and failure_info.get("has_failure"):
            failure_type = failure_info.get("failure_type", "unknown")

            # Retrieve failure patterns
            pattern_memories = self.memory.retrieve_pattern(
                failure_type=failure_type,
                k=3
            )

            for mem in pattern_memories:
                if mem.success and mem.edit_sequence:
                    # Use the successful correction from memory
                    suggestions.extend(mem.edit_sequence)
                    break

        # 3. Task-based retrieval
        if task_description:
            task_memories = self.memory.retrieve_by_task(task_description, k=2)
            for mem in task_memories:
                if mem.success and mem.edit_sequence:
                    # Merge suggestions (avoid duplicates)
                    existing_types = set((e.edit_type, e.target_id) for e in suggestions)
                    for edit in mem.edit_sequence:
                        if (edit.edit_type, edit.target_id) not in existing_types:
                            suggestions.append(edit)

        return suggestions

    def apply_with_memory(self, world_state: WorldState,
                         edit: Edit,
                         task_description: str = "") -> EditResult:
        """
        Apply an edit and store the experience in memory.

        Args:
            world_state: Current world state
            edit: Edit to apply
            task_description: Description of the task

        Returns:
            EditResult
        """
        # Apply the edit
        result = self.editor.apply_edit(world_state, edit)

        # Store in memory
        memory = Memory(
            memory_type=MemoryType.EDIT_EXPERIENCE,
            timestamp=datetime.now().timestamp(),
            context_state=world_state,
            resulting_state=result.new_state,
            edit_sequence=[edit],
            success=result.success,
            task_description=task_description,
            tags=[edit.edit_type.value, "auto_recorded"]
        )

        self.memory.store(memory)

        # Update success rate statistics
        success_count, total_count = self.edit_success_rate[edit.edit_type]
        self.edit_success_rate[edit.edit_type] = (
            success_count + (1 if result.success else 0),
            total_count + 1
        )

        return result

    def learn_from_failure(self, predicted_state: WorldState,
                          actual_state: WorldState,
                          failure_info: Dict[str, Any],
                          correction_edits: List[Edit],
                          task_description: str = "") -> None:
        """
        Learn from a failure by storing the correction pattern.

        This is called after a failure is detected and corrected.
        """
        memory = Memory(
            memory_type=MemoryType.FAILURE_PATTERN,
            timestamp=datetime.now().timestamp(),
            context_state=predicted_state,
            resulting_state=actual_state,
            edit_sequence=correction_edits,
            success=True,  # The correction was successful
            task_description=f"{task_description} [failure: {failure_info.get('failure_type', 'unknown')}]",
            tags=["failure_pattern", failure_info.get("failure_type", "unknown")]
        )

        self.memory.store(memory)

    def get_learning_statistics(self) -> Dict[str, Any]:
        """Get statistics about learning progress."""
        stats = self.memory.get_statistics()

        # Add edit success rates
        success_rates = {}
        for edit_type, (success, total) in self.edit_success_rate.items():
            success_rates[edit_type.value] = {
                "success_count": success,
                "total_count": total,
                "rate": success / total if total > 0 else 0.0
            }

        stats["edit_success_rates"] = success_rates

        return stats


# Utility functions for common memory operations

def create_edit_experience_memory(initial_state: WorldState,
                                  edits: List[Edit],
                                  final_state: WorldState,
                                  task: str,
                                  success: bool = True) -> Memory:
    """Helper function to create an edit experience memory."""
    return Memory(
        memory_type=MemoryType.EDIT_EXPERIENCE,
        timestamp=datetime.now().timestamp(),
        context_state=initial_state,
        resulting_state=final_state,
        edit_sequence=edits,
        success=success,
        task_description=task,
        tags=["edit_experience"]
    )


def create_failure_pattern_memory(predicted_state: WorldState,
                                   actual_state: WorldState,
                                   correction_edits: List[Edit],
                                   failure_type: str,
                                   task: str) -> Memory:
    """Helper function to create a failure pattern memory."""
    return Memory(
        memory_type=MemoryType.FAILURE_PATTERN,
        timestamp=datetime.now().timestamp(),
        context_state=predicted_state,
        resulting_state=actual_state,
        edit_sequence=correction_edits,
        success=True,
        task_description=f"{task} [failure: {failure_type}]",
        tags=["failure_pattern", failure_type]
    )
