# Training Data Generation

## 目录结构
```
training_data/
├── topo_generator.py    # 数据生成脚本
├── train_data.json      # 训练数据 (100个样本)
├── test_data.json       # 测试数据 (20个样本)
└── README.md            # 本文件
```

## 数据格式

每个样本包含以下字段：
- `type`: 拓扑类型 ('cycle', 'chain', 'tree')
- `nodes`: 节点列表，每个节点包含：
  - `id`: 节点ID
  - `type`: 节点类型 ('person' 或 'city_hall')
  - `likes_banana`: 是否喜欢香蕉
- `edges`: 边列表，每条边包含：
  - `source`: 源节点ID
  - `target`: 目标节点ID
- `city_hall_id`: 市政厅节点ID
- `parent_nodes`: 用于推理的父节点ID列表

## 偏好规则

### 1. 环上的规则
- **区间性**：两个喜欢者 → 夹在他们之间、且不包含市政厅的那一段的人都喜欢
- **硬规则**：市政厅里的长官永远不喜欢香蕉

#### 环上的两种场景（生成比例：30% one_like, 70% segment_like）：
a. **一个parent node喜欢**：只有这一个parent node喜欢，环上其他点都不喜欢
b. **两个parent node喜欢**：两个parent node以及它们之间的所有点都喜欢，其他部分不喜欢（segment大小均匀分布）

### 2. 链上的规则
- 距离市政厅最近的那个人一旦喜欢香蕉，则其"下游"所有人都喜欢香蕉
- 市政厅里的长官永远不喜欢香蕉

#### 链上的场景（生成比例：30% 节点1为parent, 70% 其他节点为parent）：
a. **节点1为parent node**（离city hall最近）：所有下游节点都喜欢
b. **其他节点为parent node**：从该节点开始的下游节点都喜欢，上游节点不喜欢

### 3. 树上的规则
- 从parent node开始的所有下游节点都喜欢
- 市政厅里的长官永远不喜欢香蕉

**重要**：所有parent node都标记为喜欢香蕉

## 使用方法

### 生成数据
```bash
python training_data/topo_generator.py
```

### 验证数据
```bash
python training_data/validate.py training_data/train_data.json
python training_data/validate.py training_data/test_data.json
```

### 可视化数据

#### 命令行使用
```bash
# 可视化单个样本
python training_data/visualize.py training_data/train_data.json 0

# 可视化所有环样本
python training_data/visualize.py training_data/train_data.json --all-cycles

# 可视化所有链样本
python training_data/visualize.py training_data/train_data.json --all-chains

# 可视化所有树样本
python training_data/visualize.py training_data/train_data.json --all-trees

# 可视化所有样本
python training_data/visualize.py training_data/train_data.json --all
```

#### Python代码使用
```python
from training_data.visualize import (
    visualize_sample, visualize_all_cycles, 
    visualize_all_chains, visualize_all_trees
)

# 可视化单个样本
visualize_sample('training_data/train_data.json', 0, 
                  save_path='output.png', show=False)

# 可视化所有链样本（自定义输出目录）
visualize_all_chains('training_data/train_data.json', 
                      'custom_output_dir')

# 为测试数据生成单独的可视化
visualize_all_cycles('training_data/test_data.json', 
                      'training_data/visualizations/test')
visualize_all_chains('training_data/test_data.json', 
                      'training_data/visualizations/test')
visualize_all_trees('training_data/test_data.json', 
                      'training_data/visualizations/test')
```

### 自定义参数
修改 `topo_generator.py` 中的调用参数：
```python
# 生成训练数据
generate_training_data(num_samples=100, output_file='training_data/train_data.json')

# 生成测试数据
generate_test_data(num_samples=20, output_file='training_data/test_data.json')
```

### 读取数据示例
```python
import json

with open('training_data/train_data.json', 'r') as f:
    data = json.load(f)

for sample in data:
    topo_type = sample['type']
    nodes = sample['nodes']
    edges = sample['edges']
    city_hall_id = sample['city_hall_id']
    parent_nodes = sample['parent_nodes']
```

## 统计信息

运行以下命令查看数据统计：
```bash
python -c "
import json
with open('training_data/train_data.json', 'r') as f:
    data = json.load(f)
    
type_count = {}
for item in data:
    t = item['type']
    type_count[t] = type_count.get(t, 0) + 1
    
print('Training data statistics:')
print(type_count)
"
```

## 数据特点

- 所有样本都包含5-15个节点
- 每个拓扑都有一个市政厅节点（id=0）
- parent_nodes包含用于推理的关键节点
- 所有节点都标记了是否喜欢香蕉

## 可视化说明

生成的可视化图片保存在 `training_data/visualizations/` 目录：
- 训练数据：`training_data/visualizations/`
- 测试数据：`training_data/visualizations/test/`

可视化图例：
- 灰色方框：市政厅节点（永远不喜欢香蕉）
- 红色圆圈：喜欢香蕉的人
- 绿色圆圈：不喜欢香蕉的人
- 蓝色圆圈：parent node（用于推理的关键节点，都标记为喜欢）
