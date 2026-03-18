# Editable World Model for Planning

基于论文 "Embodied Tree of Thoughts: Deliberate Manipulation Planning with Embodied World Model" 的扩展研究实现。

## 核心创新

EToT的问题是：**failure → replan**
本研究提出：**failure → detect model inconsistency → edit world → replan**

### 关键区别

| 维度 | EToT | Editable World Model |
|------|------|---------------------|
| 世界模型 | 被动仿真器 | 主动可编辑表示 |
| 失败处理 | 重规划 | 先修正模型，再规划 |
| 知识积累 | 无 | 基于记忆的持续学习 |
| 表示方式 | 隐式（仿真状态） | 显式结构化表示 |

## 项目结构

```
editable_world_model/
├── src/
│   ├── __init__.py           # 模块导出
│   ├── world_state.py        # Phase 2: 结构化世界状态
│   ├── world_editor.py       # Phase 3: 世界编辑器
│   ├── memory.py             # Phase 5: 记忆系统
│   └── experiment.py         # Phase 4: 实验框架
├── tests/
│   └── test_world_state.py   # 单元测试
├── configs/
│   └── default.yaml          # 配置文件
├── requirements.txt          # Python依赖
└── README.md                 # 本文件
```

## 实现模块

### Phase 2: 结构化世界状态表示 (`world_state.py`)

核心类:
- `WorldState`: 完整世界状态
- `ObjectState`: 单个物体状态（位姿、边界框、物理属性）
- `Relation`: 空间关系
- `Pose`: 3D位姿（SE3）
- `BBox3D`: 3D边界框
- `WorldStateDiff`: 状态差异计算

功能:
- 序列化/反序列化（JSON）
- 状态差异计算
- 碰撞检测
- 关系推理

### Phase 3: 世界编辑器 (`world_editor.py`)

核心类:
- `WorldEditor`: 世界编辑器，支持4种编辑操作
  - `EDIT_POSE`: 修改物体位姿
  - `EDIT_STATE`: 修改语义状态
  - `EDIT_RELATION`: 修改空间关系
  - `EDIT_PHYSICS`: 修改物理属性
- `FailureDetector`: 失败检测器
- `EditResult`: 编辑结果

功能:
- 编辑验证（碰撞检测、约束检查）
- Undo/Redo支持
- 批量编辑
- 失败检测和编辑建议

### Phase 5: 记忆系统 (`memory.py`)

核心类:
- `EpisodicMemory`: 情景记忆系统
- `MemoryAugmentedEditor`: 记忆增强编辑器
- `StateEmbedder`: 状态嵌入（用于相似度检索）
- `Memory`: 记忆条目

功能:
- 基于状态相似度的检索
- 失败模式学习
- 编辑建议生成
- 记忆整合（清理过期记忆）

### Phase 4: 实验框架 (`experiment.py`)

核心类:
- `ExperimentRunner`: 实验运行器
- `EvaluationMetrics`: 评估指标
- `ExperimentResult`: 实验结果
- `AblationStudy`: 消融实验

支持的对比方法:
- `EToT`: 原始EToT基线
- `EToT_SIMPLE`: 简化版EToT
- `EDITABLE_WM`: 可编辑世界模型（完整）
- `EDITABLE_WM_NO_MEMORY`: 无记忆版本

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 基础使用

```python
from src.world_state import WorldState, ObjectState, Pose, ObjectStateType
from src.world_editor import WorldEditor, EditType, Edit

# 创建世界状态
state = WorldState(scene_name="test")
obj = ObjectState(
    id="cup",
    name="cup",
    object_type="container",
    pose=Pose(position=[1, 0, 0]),
    state=ObjectStateType.STATIC
)
state.add_object(obj)

# 创建编辑器并应用编辑
editor = WorldEditor()
new_pose = Pose(position=[2, 0, 0])
result = editor.edit_pose(state, "cup", new_pose, reason="Move cup to new position")

if result.success:
    print("Edit applied successfully!")
    print(f"Diff: {result.diff}")
```

### 记忆增强编辑

```python
from src.memory import EpisodicMemory, MemoryAugmentedEditor

# 创建记忆增强编辑器
memory = EpisodicMemory()
editor = MemoryAugmentedEditor(base_editor, memory)

# 应用编辑（自动记录到记忆）
result = editor.apply_with_memory(state, edit, task_description="Pick and place task")

# 从失败中学习
editor.learn_from_failure(
    predicted_state, actual_state,
    failure_info, correction_edits,
    task_description
)

# 获取建议
suggested_edits = editor.suggest_edits(current_state, failure_info, task_description)
```

### 运行实验

```python
from src.experiment import ExperimentRunner, create_default_tasks, MethodType

# 创建实验运行器
runner = ExperimentRunner(output_dir="experiments")

# 获取任务配置
tasks = create_default_tasks()

# 运行实验
result = runner.run_experiment(
    experiment_name="comparison",
    task_configs=tasks,
    methods=[MethodType.EToT, MethodType.EDITABLE_WM],
    num_trials=10
)

# 生成报告
from src.experiment import generate_report
generate_report(result, output_file="report.md")
```

## 测试

```bash
python -m pytest tests/
```

## 后续工作

需要用户完成的步骤:

1. **Phase 1**: 安装RLBench/CoppeliaSim仿真环境
2. **Phase 4**: 运行实验收集数据
3. **超参数调优**: 根据实验结果调整参数
4. **论文写作**: 撰写研究内容和分析结果

## 引用

```bibtex
@article{xu2025etot,
  title={Embodied Tree of Thoughts: Deliberate Manipulation Planning with Embodied World Model},
  author={Xu, Wenjiang and Wang, Cindy and Fang, Rui and others},
  journal={arXiv preprint arXiv:2512.08188},
  year={2025}
}
```

## License

MIT License
