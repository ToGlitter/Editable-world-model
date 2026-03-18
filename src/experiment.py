"""
Experiment Framework for Editable World Model
Phase 4: Comparison with EToT baseline

This module provides the framework for running experiments and comparing
Editable World Model with EToT baseline.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable
from enum import Enum
import json
import time
from datetime import datetime
from pathlib import Path
import numpy as np

from world_state import WorldState
from world_editor import WorldEditor, FailureDetector, EditResult, Edit
from memory import EpisodicMemory, MemoryAugmentedEditor


class TaskType(Enum):
    """Types of manipulation tasks."""
    PICK_PLACE = "pick_place"
    OPEN_CLOSE = "open_close"
    CONTAINER = "container"
    REARRANGEMENT = "rearrangement"
    LONG_HORIZON = "long_horizon"


class MethodType(Enum):
    """Methods to compare."""
    EToT = "etot"                           # Original EToT baseline
    EToT_SIMPLE = "etot_simple"             # Simplified EToT
    EDITABLE_WM = "editable_wm"             # Editable World Model (ours)
    EDITABLE_WM_NO_MEMORY = "editable_wm_no_mem"  # Ours without memory


@dataclass
class TaskConfig:
    """Configuration for a single task."""
    task_id: str
    task_type: TaskType
    description: str
    initial_state_file: Optional[str] = None
    goal_condition: Dict[str, Any] = field(default_factory=dict)
    max_steps: int = 10
    time_limit: float = 300.0  # seconds
    difficulty: str = "medium"  # easy, medium, hard

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type.value,
            "description": self.description,
            "initial_state_file": self.initial_state_file,
            "goal_condition": self.goal_condition,
            "max_steps": self.max_steps,
            "time_limit": self.time_limit,
            "difficulty": self.difficulty
        }


@dataclass
class TrialResult:
    """Result of a single trial."""
    task_id: str
    method: MethodType
    trial_number: int

    # Success metrics
    success: bool = False
    completion_rate: float = 0.0  # Fraction of goal achieved

    # Efficiency metrics
    num_steps: int = 0
    num_edits: int = 0
    num_replans: int = 0
    planning_time: float = 0.0
    execution_time: float = 0.0
    total_time: float = 0.0

    # Quality metrics
    world_model_accuracy: float = 0.0  # How well world model matched reality
    edit_success_rate: float = 0.0
    memory_hits: int = 0

    # Additional data
    final_state: Optional[WorldState] = None
    trajectory: List[WorldState] = field(default_factory=list)
    edits_applied: List[Edit] = field(default_factory=list)
    error_message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "method": self.method.value,
            "trial_number": self.trial_number,
            "success": self.success,
            "completion_rate": self.completion_rate,
            "num_steps": self.num_steps,
            "num_edits": self.num_edits,
            "num_replans": self.num_replans,
            "planning_time": self.planning_time,
            "execution_time": self.execution_time,
            "total_time": self.total_time,
            "world_model_accuracy": self.world_model_accuracy,
            "edit_success_rate": self.edit_success_rate,
            "memory_hits": self.memory_hits,
            "error_message": self.error_message
        }


@dataclass
class ExperimentResult:
    """Complete results for an experiment."""
    experiment_name: str
    timestamp: str
    task_results: Dict[str, List[TrialResult]] = field(default_factory=dict)

    def get_summary(self) -> Dict[str, Any]:
        """Generate summary statistics."""
        summary = {
            "experiment_name": self.experiment_name,
            "timestamp": self.timestamp,
            "tasks": {}
        }

        for task_id, trials in self.task_results.items():
            task_summary = {
                "total_trials": len(trials),
                "success_rate": np.mean([t.success for t in trials]),
                "avg_steps": np.mean([t.num_steps for t in trials]),
                "avg_time": np.mean([t.total_time for t in trials]),
                "avg_edits": np.mean([t.num_edits for t in trials]),
                "avg_replans": np.mean([t.num_replans for t in trials])
            }
            summary["tasks"][task_id] = task_summary

        return summary

    def save(self, filepath: str) -> None:
        """Save experiment results."""
        data = {
            "experiment_name": self.experiment_name,
            "timestamp": self.timestamp,
            "summary": self.get_summary(),
            "task_results": {
                task_id: [t.to_dict() for t in trials]
                for task_id, trials in self.task_results.items()
            }
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)


class EvaluationMetrics:
    """Compute evaluation metrics for comparison."""

    @staticmethod
    def compute_success_rate(results: List[TrialResult]) -> float:
        """Compute success rate across trials."""
        if not results:
            return 0.0
        return np.mean([r.success for r in results])

    @staticmethod
    def compute_efficiency_score(results: List[TrialResult]) -> float:
        """
        Compute efficiency score (lower is better).

        Considers steps, time, and edits.
        """
        if not results:
            return float('inf')

        successful = [r for r in results if r.success]
        if not successful:
            return float('inf')

        avg_steps = np.mean([r.num_steps for r in successful])
        avg_time = np.mean([r.total_time for r in successful])
        avg_edits = np.mean([r.num_edits for r in successful])

        # Weighted combination
        return 0.4 * avg_steps + 0.3 * (avg_time / 10) + 0.3 * avg_edits

    @staticmethod
    def compute_world_model_accuracy(results: List[TrialResult]) -> float:
        """Compute average world model prediction accuracy."""
        if not results:
            return 0.0
        return np.mean([r.world_model_accuracy for r in results])

    @staticmethod
    def compute_replanning_efficiency(results: List[TrialResult]) -> float:
        """
        Compute replanning efficiency.

        Ratio of successful replans to total replans.
        """
        if not results:
            return 0.0

        total_replans = sum(r.num_replans for r in results)
        if total_replans == 0:
            return 1.0  # No replanning needed is efficient

        # Success rate with replanning
        return np.mean([r.success for r in results if r.num_replans > 0])

    @staticmethod
    def generate_comparison_table(results_by_method: Dict[MethodType, List[TrialResult]]) -> str:
        """Generate LaTeX comparison table."""
        lines = [
            "\\begin{table}[h]",
            "\\centering",
            "\\begin{tabular}{lcccc}",
            "\\toprule",
            "Method & Success Rate (\\%) & Avg Steps & Avg Time (s) & Avg Edits \\\\",
            "\\midrule"
        ]

        for method, results in results_by_method.items():
            success_rate = EvaluationMetrics.compute_success_rate(results) * 100
            avg_steps = np.mean([r.num_steps for r in results]) if results else 0
            avg_time = np.mean([r.total_time for r in results]) if results else 0
            avg_edits = np.mean([r.num_edits for r in results]) if results else 0

            lines.append(
                f"{method.value} & {success_rate:.1f} & {avg_steps:.1f} & {avg_time:.1f} & {avg_edits:.1f} \\\\"
            )

        lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{Comparison of methods on manipulation tasks}",
            "\\label{tab:comparison}",
            "\\end{table}"
        ])

        return "\n".join(lines)


class ExperimentRunner:
    """Runner for experiments comparing methods."""

    def __init__(self, output_dir: str = "experiments"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        self.editor = WorldEditor()
        self.failure_detector = FailureDetector()

    def run_trial(self,
                  task_config: TaskConfig,
                  method: MethodType,
                  trial_number: int,
                  initial_state: Optional[WorldState] = None) -> TrialResult:
        """
        Run a single trial.

        This is a placeholder - actual implementation would need
        integration with RLBench or real robot.
        """
        result = TrialResult(
            task_id=task_config.task_id,
            method=method,
            trial_number=trial_number
        )

        start_time = time.time()

        try:
            # Load or create initial state
            if initial_state is None and task_config.initial_state_file:
                initial_state = WorldState.load(task_config.initial_state_file)
            elif initial_state is None:
                # Create default initial state
                initial_state = WorldState(scene_name=task_config.task_id)

            current_state = initial_state
            result.trajectory.append(current_state.copy())

            # Run based on method
            if method == MethodType.EToT:
                result = self._run_etot(task_config, current_state, result)
            elif method == MethodType.EToT_SIMPLE:
                result = self._run_etot_simple(task_config, current_state, result)
            elif method == MethodType.EDITABLE_WM:
                result = self._run_editable_wm(task_config, current_state, result, use_memory=True)
            elif method == MethodType.EDITABLE_WM_NO_MEMORY:
                result = self._run_editable_wm(task_config, current_state, result, use_memory=False)

        except Exception as e:
            result.error_message = str(e)
            result.success = False

        result.total_time = time.time() - start_time
        return result

    def _run_etot(self, task_config: TaskConfig,
                  initial_state: WorldState,
                  result: TrialResult) -> TrialResult:
        """
        Run EToT baseline.

        EToT: failure -> replan
        """
        # Placeholder implementation
        # In practice, this would implement the full EToT algorithm
        # with Priori Branching and Reflective Branching

        current_state = initial_state
        step = 0

        planning_start = time.time()

        # Simulate EToT planning
        while step < task_config.max_steps:
            # Plan action
            # (In practice: generate plan with Priori Branching)
            result.num_steps += 1

            # Simulate execution
            # (In practice: execute on robot/simulator)

            # Check for failure
            # (In practice: compare predicted vs actual)

            # EToT: on failure, replan using Reflective Branching
            if self._simulate_failure(task_config, step):
                result.num_replans += 1
                # Replan using Reflective Branching

            step += 1

            # Check goal
            if self._check_goal(current_state, task_config.goal_condition):
                result.success = True
                result.completion_rate = 1.0
                break

        result.planning_time = time.time() - planning_start
        result.final_state = current_state

        return result

    def _run_etot_simple(self, task_config: TaskConfig,
                         initial_state: WorldState,
                         result: TrialResult) -> TrialResult:
        """
        Run simplified EToT without full tree search.
        """
        current_state = initial_state
        step = 0

        while step < task_config.max_steps:
            result.num_steps += 1

            if self._simulate_failure(task_config, step):
                result.num_replans += 1

            step += 1

            if self._check_goal(current_state, task_config.goal_condition):
                result.success = True
                result.completion_rate = 1.0
                break

        result.final_state = current_state
        return result

    def _run_editable_wm(self, task_config: TaskConfig,
                         initial_state: WorldState,
                         result: TrialResult,
                         use_memory: bool = True) -> TrialResult:
        """
        Run Editable World Model.

        Editable WM: failure -> detect inconsistency -> edit world -> replan
        """
        current_state = initial_state
        step = 0

        # Setup editor with/without memory
        if use_memory:
            memory = EpisodicMemory()
            editor = MemoryAugmentedEditor(self.editor, memory)
        else:
            editor = self.editor

        while step < task_config.max_steps:
            planning_start = time.time()

            # Predict next state (world model prediction)
            predicted_state = self._predict_next_state(current_state, task_config)

            # Execute action
            result.num_steps += 1
            execution_start = time.time()
            actual_state = self._simulate_execution(current_state, task_config, step)
            result.execution_time += time.time() - execution_start

            # Detect failure
            failure_info = self.failure_detector.detect_failure(predicted_state, actual_state)

            if failure_info["has_failure"]:
                # Editable WM approach: edit world model first
                result.num_edits += 1

                # Suggest edits based on failure
                if isinstance(editor, MemoryAugmentedEditor):
                    suggested_edits = editor.suggest_edits(
                        current_state,
                        failure_info,
                        task_config.description
                    )
                else:
                    suggested_edits = self.failure_detector.suggest_edit(
                        predicted_state, actual_state, failure_info
                    )

                # Apply edits to correct world model
                for edit in suggested_edits:
                    if isinstance(editor, MemoryAugmentedEditor):
                        edit_result = editor.apply_with_memory(
                            current_state, edit, task_config.description
                        )
                    else:
                        edit_result = editor.apply_edit(current_state, edit)

                    if edit_result.success:
                        current_state = edit_result.new_state
                        result.edits_applied.append(edit)

                # Learn from failure if using memory
                if isinstance(editor, MemoryAugmentedEditor) and suggested_edits:
                    editor.learn_from_failure(
                        predicted_state, actual_state,
                        failure_info, suggested_edits,
                        task_config.description
                    )

                # Now replan with corrected world model
                result.num_replans += 1

            else:
                # No failure, continue with actual state
                current_state = actual_state

            result.trajectory.append(current_state.copy())
            result.planning_time += time.time() - planning_start

            step += 1

            # Check goal
            if self._check_goal(current_state, task_config.goal_condition):
                result.success = True
                result.completion_rate = 1.0
                break

        result.final_state = current_state

        # Calculate world model accuracy
        result.world_model_accuracy = self._calculate_wm_accuracy(result.trajectory)

        # Get memory hits if applicable
        if isinstance(editor, MemoryAugmentedEditor):
            stats = editor.get_learning_statistics()
            result.memory_hits = stats.get("successful_edits", 0)

        return result

    def _simulate_failure(self, task_config: TaskConfig, step: int) -> bool:
        """Simulate failure occurrence (placeholder)."""
        # In practice, this would be determined by actual execution
        # For simulation, use task difficulty to set failure probability
        failure_probs = {
            "easy": 0.1,
            "medium": 0.2,
            "hard": 0.3
        }
        prob = failure_probs.get(task_config.difficulty, 0.2)
        return np.random.random() < prob

    def _check_goal(self, state: WorldState, goal_condition: Dict[str, Any]) -> bool:
        """Check if goal is achieved (placeholder)."""
        # In practice, check if goal conditions are met
        # Placeholder: always return False to simulate incomplete tasks
        return False

    def _predict_next_state(self, current_state: WorldState,
                           task_config: TaskConfig) -> WorldState:
        """Predict next state using world model (placeholder)."""
        # In practice, use physics simulator or learned model
        return current_state.copy()

    def _simulate_execution(self, current_state: WorldState,
                           task_config: TaskConfig, step: int) -> WorldState:
        """Simulate execution on robot (placeholder)."""
        # In practice, execute on real robot or simulator
        return current_state.copy()

    def _calculate_wm_accuracy(self, trajectory: List[WorldState]) -> float:
        """Calculate world model prediction accuracy."""
        # Placeholder implementation
        return 0.8

    def run_experiment(self,
                       experiment_name: str,
                       task_configs: List[TaskConfig],
                       methods: List[MethodType],
                       num_trials: int = 10) -> ExperimentResult:
        """
        Run a full experiment comparing methods.

        Args:
            experiment_name: Name of the experiment
            task_configs: List of task configurations
            methods: List of methods to compare
            num_trials: Number of trials per task per method

        Returns:
            ExperimentResult with all results
        """
        result = ExperimentResult(
            experiment_name=experiment_name,
            timestamp=datetime.now().isoformat()
        )

        for task_config in task_configs:
            print(f"\nRunning task: {task_config.task_id}")
            task_results = []

            for method in methods:
                print(f"  Method: {method.value}")

                for trial in range(num_trials):
                    print(f"    Trial {trial + 1}/{num_trials}...", end=" ")

                    trial_result = self.run_trial(task_config, method, trial)
                    task_results.append(trial_result)

                    status = "✓" if trial_result.success else "✗"
                    print(f"{status}")

            result.task_results[task_config.task_id] = task_results

        # Save results
        result_file = self.output_dir / f"{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        result.save(str(result_file))

        return result


class AblationStudy:
    """Run ablation studies to evaluate component contributions."""

    def __init__(self, base_runner: ExperimentRunner):
        self.runner = base_runner

    def run_ablation(self, task_configs: List[TaskConfig]) -> Dict[str, ExperimentResult]:
        """
        Run ablation study.

        Ablation configurations:
        - Full system (all components)
        - Without Priori Branching
        - Without Reflective Branching
        - Without Memory
        - Without Physics Simulation (VGM baseline)
        """
        results = {}

        # Full system
        print("Running: Full System")
        results["full"] = self.runner.run_experiment(
            "ablation_full",
            task_configs,
            [MethodType.EDITABLE_WM],
            num_trials=5
        )

        # Without memory
        print("Running: Without Memory")
        results["no_memory"] = self.runner.run_experiment(
            "ablation_no_memory",
            task_configs,
            [MethodType.EDITABLE_WM_NO_MEMORY],
            num_trials=5
        )

        # Other ablations would be implemented similarly
        # by creating method variants

        return results


# Utility functions

def create_default_tasks() -> List[TaskConfig]:
    """Create default set of tasks for evaluation."""
    tasks = [
        # Short-horizon tasks (similar to EToT paper)
        TaskConfig(
            task_id="task1_container",
            task_type=TaskType.CONTAINER,
            description="Pick and place object into container",
            max_steps=3,
            difficulty="easy"
        ),
        TaskConfig(
            task_id="task2_drawer",
            task_type=TaskType.OPEN_CLOSE,
            description="Open drawer and place object inside",
            max_steps=4,
            difficulty="medium"
        ),
        TaskConfig(
            task_id="task3_rearrangement",
            task_type=TaskType.REARRANGEMENT,
            description="Rearrange objects to target positions",
            max_steps=5,
            difficulty="medium"
        ),
        # Long-horizon tasks
        TaskConfig(
            task_id="task4_long_horizon",
            task_type=TaskType.LONG_HORIZON,
            description="Multi-stage manipulation task",
            max_steps=8,
            difficulty="hard"
        ),
    ]

    return tasks


def generate_report(experiment_result: ExperimentResult,
                   output_file: str = "report.md") -> str:
    """Generate a markdown report of experiment results."""
    lines = [
        f"# Experiment Report: {experiment_result.experiment_name}",
        f"\nTimestamp: {experiment_result.timestamp}",
        "\n## Summary\n"
    ]

    summary = experiment_result.get_summary()

    for task_id, task_summary in summary["tasks"].items():
        lines.extend([
            f"\n### {task_id}",
            f"- Success Rate: {task_summary['success_rate']:.2%}",
            f"- Average Steps: {task_summary['avg_steps']:.2f}",
            f"- Average Time: {task_summary['avg_time']:.2f}s",
            f"- Average Edits: {task_summary['avg_edits']:.2f}",
            f"- Average Replans: {task_summary['avg_replans']:.2f}"
        ])

    # Add comparison table
    lines.extend([
        "\n## LaTeX Table\n",
        "```latex"
    ])

    # Group results by method
    results_by_method: Dict[MethodType, List[TrialResult]] = defaultdict(list)
    for task_results in experiment_result.task_results.values():
        for trial in task_results:
            results_by_method[trial.method].append(trial)

    lines.append(EvaluationMetrics.generate_comparison_table(results_by_method))

    lines.extend([
        "```",
        "\n---",
        f"\nGenerated: {datetime.now().isoformat()}"
    ])

    report = "\n".join(lines)

    with open(output_file, 'w') as f:
        f.write(report)

    return report
