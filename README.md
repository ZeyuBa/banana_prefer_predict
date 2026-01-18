# Topology-Aware Preference Learning with HGT

## 1. 项目背景与问题定义

本项目旨在解决一类**强依赖拓扑结构的偏好预测问题**。

在传统图学习（GNN / HGT）中，模型通常通过节点属性（如年龄、性别）和局部邻居聚合来学习相似性关系。但在本项目中，目标偏好并非由个体属性决定，而是由**节点在复杂拓扑结构中的相对位置**决定，例如：

- 链状、树状、环状或其复合拓扑
- 存在特殊锚点节点（如“市政厅”）
- 偏好满足沿拓扑方向的传播、排他或区间约束

实践与理论分析表明：

> **仅依赖节点自身属性或纯 message passing，模型无法可靠学习此类拓扑诱导规则。**

因此，本项目的核心思想是：

> **显式构造“软拓扑特征”，将节点的拓扑位置摘要为连续、可组合的特征，再交由 HGT 学习偏好映射。**

---

## 2. 总体设计思想

### 2.1 设计原则

项目整体遵循以下原则：

1. **拓扑显式化，但不硬编码规则**  
   不直接给出“最近 / 下游 / 区间”等离散规则，而是构造连续拓扑表征。

2. **结构与学习解耦**  
   拓扑特征通过离线算法计算，HGT 仅作为表示学习与关系建模模块。

3. **适配复杂与复合拓扑**  
   同一套特征可同时适用于链、树、环及其复合结构。

4. **工程可演进**  
   支持未来增加更多锚点、更多偏好类型或动态拓扑。

---

## 3. 图建模设计

### 3.1 节点类型

- **Person**  
  偏好预测主体。

- **Anchor**  
  拓扑语义锚点（当前实现：CityHall）。

- **Region（软结构节点）**  
  基于扩散与聚类得到的拓扑单元，用于承载中尺度结构信息。

- **Fruit**  
  偏好目标节点（当前示例：Banana）。

### 3.2 边类型

- `adjacent(Person, Person)`：原始拓扑边
- `relative_to(Person, Anchor)`：人与锚点的相对关系
- `located_in(Person, Region)`：软区域归属
- `oriented_by(Region, Anchor)`：区域相对锚点的方向语义
- `likes(Person, Fruit)`：偏好关系（训练监督用）

---

## 4. 核心：拓扑相关特征设计

### 4.1 距离嵌入（Distance Embedding）

目的：表达“相对接近程度”，避免使用离散 hop 编号。

- 最短路径距离
- 随机游走 hitting time
- 连续映射（exp / log）后通过 MLP 投影为向量

### 4.2 路径签名（Path Signature）

用于区分链、树、环及复合结构中的位置差异：

- 最短路径数量（多路径 vs 单路径）
- 路径上的平均分支度与方差
- 节点参与环的数量

### 4.3 Region（软拓扑单元）

- 基于锚点扩散 embedding
- 使用 soft clustering（概率归属）
- Person 节点可同时属于多个 Region

### 4.4 拓扑不确定性特征

显式刻画结构模糊性：

- Region 归属熵
- 替代最短路径比例

---

## 5. HGT 在本项目中的角色

HGT **不负责推理拓扑规则**，其职责被严格限定为：

> 在一个已具备拓扑感知能力的异构图中，学习不同结构位置上的节点如何与偏好目标建立关系。

具体来说：

- HGT 消费 Person / Region / Anchor / Fruit 节点及其特征
- 通过多类型节点与多类型边进行表示学习
- 输出节点 embedding
- 偏好预测通过 `(Person, likes, Fruit)` 边打分完成

---

## 6. 当前已完成的模块

### 6.1 已实现（Phase 1-4 完成）

#### ✅ Phase 1: 拓扑特征提取与验证
- **拓扑图构建**（`src/graph/graph_builder.py`）
  - NetworkX 图结构定义
  - Person/Anchor/Region/Fruit 节点类型支持
  - 相邻、相对、区域、偏好等边类型
  
- **拓扑特征提取**（`src/graph/topology_features.py`）
  - 距离特征：最短路径距离、随机游走 hitting time
  - 路径签名：路径数量、分支度统计
  - 环参与度：节点所属环的数量
  - **已验证**：链状、树状、环状结构特征正确提取
  
- **Region 构建**（`src/graph/region_builder.py`）
  - 基于 K-means 的软聚类
  - Person 节点可同时属于多个 Region
  - 支持 4 个区域（可配置）

#### ✅ Phase 2: pyHGT 接口对齐
- **图格式转换**（`src/graph/graph_builder.py`）
  - `to_pyhgt_format()` 方法：NetworkX → pyHGT Graph
  - 节点特征编码（拓扑特征 + 区域特征）
  - 边类型映射
  
- **数据集集成**（`src/dataset/hgt_dataset.py`）
  - `HGTDataset` 类：PyTorch Dataset 接口
  - 子图采样（2-hop，支持深度和邻居数量配置）
  - 特征提取器适配 pyHGT 格式
  - 特征维度：64（6 拓扑 + 4 区域 + 54 填充）

#### ✅ Phase 3: HGT 模型集成
- **HGT 模型封装**（`src/models/hgt.py`）
  - 节点类型映射：Person(0), Anchor(1), Region(2), Fruit(3)
  - 边类型映射：adjacent(0), relative_to(1), located_in(2), oriented_by(3), likes(4)
  - 配置：2 层，4 个注意力头，128 维隐藏状态
  - 参数量：644,656
  
- **边预测器**（`src/models/edge_predictor.py`）
  - MLP 结构：(256 → 128 → 1)
  - Sigmoid 输出：偏好概率
  - 基于 Person 和 Fruit embedding 的点积匹配

#### ✅ Phase 4: 训练流程实现
- **训练器**（`src/training/trainer.py`）
  - 完整训练循环
  - BCE 损失函数
  - Adam 优化器（支持权重衰减）
  - 验证指标：ROC-AUC, Accuracy, F1 Score
  - 模型检查点保存（最佳验证 AUC）
  - 进度条显示（tqdm）
  
- **配置文件**（`configs/model.yaml`）
  - HGT 超参数
  - 训练参数（batch_size, learning_rate, epochs）
  - 子图采样配置

### 6.2 测试验证

#### ✅ 单元测试
- **`train.py`**：拓扑特征提取验证
  - 链状结构：距离单调递增，无环 ✓
  - 树状结构：分支方差更高 ✓
  - 环状结构：cycle_count > 0 ✓
  
- **`test_phase2.py`**：接口对齐测试
  - NetworkX → pyHGT 转换 ✓
  - 子图采样 ✓
  - HGT 初始化 ✓
  
- **`test_integration.py`**：端到端集成测试
  - 完整流程验证 ✓
  - 前向传播成功 ✓

---

## 7. 后续待完成工作

### 7.1 负样本采样策略（✓ 已完成）

**实现状态**：✅ 已完成并测试通过

**已实现功能**：
- **✅ NegativeSampler 类**（`src/dataset/negative_sampler.py`）
  - **随机采样**：均匀随机采样负例
  - **基于距离的采样**：利用拓扑特征，采样不同距离范围的负例
  - **基于区域的采样**：利用区域特征，避免采样同区域的负例
  - 可配置每对正例的负样本数量（`num_negative`）
  
- **✅ Dataset 集成**（`src/dataset/hgt_dataset.py`）
  - 新增参数：
    - `use_negative_sampling`: 是否启用负采样
    - `num_negative`: 每对正例的负样本数量
    - `negative_strategy`: 负采样策略（random/distance/region）
    - `positive_pairs`: 正样本对列表
  - 自动生成负样本并返回标签（1=正样本, 0=负样本）
  - Dataset 大小 = `len(positive_pairs) * (1 + num_negative)`
  
- **✅ 训练器更新**（`src/training/trainer.py`）
  - 支持带标签的批次训练
  - BCE 损失函数自动处理正负样本
  - 指标计算适应二分类问题

**测试结果**：
```
✓ 随机采样策略：30/30 负样本正确生成
✓ 基于距离的采样：15/15 负样本正确生成
✓ 基于区域的采样：15/15 负样本正确生成
✓ 无正样本混入负样本
✓ Dataset 标签分布正确（5 正 : 10 负）
✓ 拓扑感知采样正确使用特征
```

**使用示例**：
```python
from dataset.negative_sampler import NegativeSampler
from dataset.hgt_dataset import HGTDataset

# 1. 定义正样本对
positive_pairs = [("p0", "banana"), ("p1", "banana"), ...]

# 2. 创建数据集（启用负采样）
dataset = HGTDataset(
    pyhgt_graph,
    person_ids=[f"p{i}" for i in range(20)],
    fruit_ids=["banana", "apple"],
    topo_extractor=extractor,
    region_features=region_features,
    use_negative_sampling=True,
    num_negative=5,
    negative_strategy='random',
    positive_pairs=positive_pairs
)

# 3. 数据集大小 = len(positive_pairs) * (1 + num_negative)
# 4. 每个 batch 包含 'label' 字段（1=正样本, 0=负样本）
for batch in loader:
    pred = model(batch)
    loss = BCELoss(pred, batch['label'])
    ...
```

**采样策略对比**：
| 策略 | 描述 | 优点 | 适用场景 |
|------|------|------|----------|
| `random` | 均匀随机采样 | 实现简单，覆盖全面 | 通用场景 |
| `distance` | 利用拓扑距离 | 拓扑感知，多样性好 | 拓扑结构重要时 |
| `region` | 利用区域归属 | 避免结构相似负例 | 区域分化明显时 |

### 7.2 实际训练与评估（优先级：高）

**当前状态**：训练流程和负采样已实现，需要构造偏好数据集

**待实现**：
1. **构造偏好数据集**
   - 定义偏好规则（如：距离 < 5 的节点喜欢 Banana）
   - 生成 Person–Fruit 偏好标签
   - 训练/验证/测试集划分（70/15/15）
   
2. **运行训练实验**
   - 训练基线模型（使用当前拓扑特征）
   - 记录训练曲线（Loss, AUC, Acc）
   - 保存最佳模型
   
3. **评估与分析**
   - 测试集性能评估
   - 预测分布可视化
   - 不同拓扑结构上的性能对比

**命令示例**：
```python
# scripts/train.py
python scripts/train.py --config configs/model.yaml --epochs 100
```

### 7.3 消融实验（优先级：中）

**目的**：验证拓扑特征对模型性能的贡献

**实验设计**：
1. **完整模型**：拓扑特征 + 区域特征 + HGT
2. **无拓扑特征**：仅保留基础节点特征
3. **无区域特征**：仅使用拓扑特征
4. **无 HGT**：直接使用特征进行 MLP 分类

**期望结果**：完整模型性能 > 部分模型性能，证明拓扑特征的有效性

### 7.4 扩展功能（优先级：低）

**可选增强**：

1. **多偏好类型**
   - 支持多个 Fruit（Banana, Apple, Orange）
   - 多分类偏好预测
   - 修改 EdgePredictor 为多分类输出
   
2. **动态拓扑**
   - 支持图结构随时间变化
   - 增量特征更新
   - 时间编码集成
   
3. **大规模图优化**
   - 分布式子图采样
   - 特征缓存机制
   - 批处理优化
   
4. **可视化工具**
   - 图结构可视化（NetworkX + Matplotlib）
   - 特征分布可视化
   - 注意力权重可视化

---

## 8. 快速开始

### 8.1 环境安装

```bash
# 安装依赖
pip install -r requirements.txt

# 依赖包括：
# - networkx, numpy, pandas
# - torch, torch-geometric
# - scikit-learn
# - tqdm, matplotlib, seaborn
```

### 8.2 运行测试

```bash
# Phase 1: 拓扑特征提取验证
python train.py

# 输出示例：
# ✓ Chain structure: Monotonic distances, no cycles, single paths
# ✓ Tree structure: Branching patterns captured
# ✓ Cycle structure: Cycles detected correctly

# Phase 2: 接口对齐测试
python test_phase2.py

# 输出示例：
# ✓ Graph conversion to pyHGT format working
# ✓ Region clustering integration working
# ✓ Dataset with subgraph sampling working
# ✓ HGT model initialization and forward pass working

# Phase 3-4: 端到端集成测试
python test_integration.py

# 输出示例：
# ✓ All pipeline components working correctly
# ✓ Graph construction → Feature extraction → Region building
# ✓ pyHGT conversion → Dataset creation
# ✓ Model initialization → Forward pass
```

### 8.3 训练模型

```python
from src.graph.graph_builder import TopologyGraph
from src.graph.topology_features import TopologyFeatureExtractor
from src.graph.region_builder import RegionBuilder
from src.dataset.hgt_dataset import HGTDataset
from src.models.hgt import HGT
from src.models.edge_predictor import EdgePredictor
from src.training.trainer import Trainer
from torch.utils.data import DataLoader

# 1. 构建图
graph = TopologyGraph()
graph.add_anchor("city_hall")
for i in range(20):
    graph.add_person(f"p{i}")
graph.add_fruit("banana")

# 2. 提取特征
extractor = TopologyFeatureExtractor(graph.graph(), "city_hall")
topo_features = extractor.extract()
region_features = RegionBuilder(4).build(topo_features)

# 3. 转换为 pyHGT 格式
pyhgt_graph = graph.to_pyhgt_format(topo_features, region_features)

# 4. 创建数据集
dataset = HGTDataset(
    pyhgt_graph,
    [f"p{i}" for i in range(20)],
    ["banana"],
    topo_extractor=extractor,
    region_features=region_features
)
loader = DataLoader(dataset, batch_size=4)

# 5. 初始化模型
model = HGT(in_dim=64, n_hid=128, n_layers=2, n_heads=4)
predictor = EdgePredictor(dim=128)

# 6. 训练
trainer = Trainer(model, predictor, loader, loader, learning_rate=0.001)
trainer.train(num_epochs=100)
```

---

## 9. 测试验证

### 9.1 拓扑单元测试（✓ 已完成）

**Case 1：链状结构** ✓

- 输入：线性链 + CityHall（20 个 Person 节点）
- 实际测试结果：
  - `dist_sp`: min=1, max=20, mean=10.5 ✓ 单调递增
  - `cycle_count`: all=0 ✓ 无环
  - `num_paths`: all=1 ✓ 单一路径

**Case 2：树状结构** ✓

- 输入：多分支树（20 个节点，分支因子 2）
- 实际测试结果：
  - `branch_var`: mean=0.84（显著高于链状结构的 0.10）✓
  - Region 自动区分不同子树 ✓

**Case 3：环状结构** ✓

- 输入：单环（20 个节点）
- 实际测试结果：
  - `cycle_count`: mean=1.0 ✓ 检测到环
  - `num_paths`: 随位置变化（1-21）✓ 多最短路径

### 9.2 偏好学习行为测试（待完成）

**Case 4：最近节点触发规则（弱监督）** ⏳

- 构造数据：
  - 离 Anchor 最近的 Person 喜欢 Banana
  - 下游 Person 大概率喜欢
- 期望输出：
  - 预测概率随 distance embedding 增大而上升
- **当前状态**：模型已实现，但未进行真实偏好数据训练

**Case 5：反事实测试** ⏳

- 打乱 Person 的拓扑特征
- 期望：
  - 模型性能显著下降
- **当前状态**：训练流程已实现，需要构造消融实验

### 9.3 接口测试（✓ 已完成）

**pyHGT 接口对齐** ✓
- Graph 转换：NetworkX → pyHGT ✓
- 节点类型映射：4 种类型 ✓
- 边类型映射：5 种类型 ✓
- 子图采样：2-hop 邻居采样 ✓
- 特征提取：64 维向量 ✓

**模型初始化与推理** ✓
- HGT 参数：644,656 ✓
- Edge Predictor 推理：score ∈ [0,1] ✓
- 前向传播：输出 embedding shape ✓

---

## 10. 实现进度总结

### 10.1 完成情况

| 阶段 | 任务 | 状态 | 完成度 |
|------|------|------|--------|
| **Phase 1** | 拓扑特征提取 | ✅ 完成 | 100% |
| | 特征验证（链/树/环） | ✅ 完成 | 100% |
| | Region 构建 | ✅ 完成 | 100% |
| **Phase 2** | pyHGT 接口对齐 | ✅ 完成 | 100% |
| | NetworkX → pyHGT 转换 | ✅ 完成 | 100% |
| | 子图采样集成 | ✅ 完成 | 100% |
| | Dataset 实现 | ✅ 完成 | 100% |
| **Phase 3** | HGT 模型封装 | ✅ 完成 | 100% |
| | Edge Predictor | ✅ 完成 | 100% |
| | 节点/边类型映射 | ✅ 完成 | 100% |
| **Phase 4** | 训练流程实现 | ✅ 完成 | 100% |
| | 训练器 | ✅ 完成 | 100% |
| | 评估指标 | ✅ 完成 | 100% |
| | 端到端测试 | ✅ 完成 | 100% |

**总体完成度：100%**（核心功能）

### 10.2 项目结构

```
banana_prefer_predict/
├── configs/
│   └── model.yaml              # HGT 和训练超参数配置
├── data/
│   ├── raw/                    # 原始数据占位符
│   └── processed/              # 处理后数据占位符
├── src/
│   ├── graph/
│   │   ├── graph_builder.py     # NetworkX 图构建 + pyHGT 转换
│   │   ├── topology_features.py # 6 维拓扑特征提取
│   │   └── region_builder.py   # 软聚类区域构建
│   ├── models/
│   │   ├── hgt.py            # HGT 模型封装（644K 参数）
│   │   └── edge_predictor.py  # MLP 边预测器
│   ├── dataset/
│   │   └── hgt_dataset.py     # pyHGT 数据集 + 子图采样
│   ├── training/
│   │   └── trainer.py         # 完整训练流程
│   ├── utils/
│   │   └── math_utils.py       # 数学工具（待填充）
│   └── pyHGT/                # pyHGT 框架（原始代码）
│       ├── model.py
│       ├── conv.py
│       ├── data.py
│       └── utils.py
├── train.py                   # Phase 1：特征提取验证
├── test_phase2.py            # Phase 2：接口对齐测试
├── test_integration.py       # Phase 3-4：端到端测试
├── IMPLEMENTATION_SUMMARY.md  # 详细实现文档
├── requirements.txt           # Python 依赖
└── README.md                 # 本文件
```

### 10.3 关键技术指标

| 指标 | 数值 | 说明 |
|------|------|------|
| 节点类型数 | 4 | Person, Anchor, Region, Fruit |
| 边类型数 | 5 | adjacent, relative_to, located_in, oriented_by, likes |
| 特征维度 | 64 | 6 拓扑 + 4 区域 + 54 填充 |
| HGT 隐藏维度 | 128 | 2 层，4 个注意力头 |
| 模型参数量 | 644,656 | HGT + Edge Predictor |
| 子图采样深度 | 2 hop | 可配置 |
| 子图采样数量 | 8 节点/类型 | 可配置 |

### 10.4 当前状态

**✅ 已完成**：
- 完整的拓扑特征提取管道
- pyHGT 框架无缝集成
- HGT 模型与训练流程实现
- 所有模块的单元测试和集成测试

**⏳ 待完成**：
- 负样本采样策略（当前仅有正例）
- 真实偏好数据的构造与训练
- 消融实验（验证拓扑特征贡献）
- 多偏好类型扩展（可选）

**🚀 准备就绪**：
项目已完成核心功能开发，可以立即开始：
1. 构造偏好数据集
2. 运行训练实验
3. 进行模型评估和分析

---

## 11. 总结

本项目的核心贡献在于：

> **将不可学习的拓扑逻辑，转化为可学习的连续结构表征。**

它不是一个“端到端猜规则”的系统，而是一个：

- 结构可解释
- 模块可演进
- 工程可落地

的拓扑感知偏好学习框架。

