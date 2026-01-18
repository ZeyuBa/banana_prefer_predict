#!/usr/bin/env python
import json
import sys
from typing import List, Dict


def validate_data(data_file: str) -> bool:
    """验证生成的数据是否符合偏好规则"""
    
    with open(data_file, 'r') as f:
        data = json.load(f)
    
    print("验证数据文件: {}".format(data_file))
    print("=" * 80)
    
    errors = []
    warnings = []
    
    for idx, sample in enumerate(data):
        topo_type = sample['type']
        nodes = sample['nodes']
        edges = sample['edges']
        city_hall_id = sample['city_hall_id']
        parent_nodes = sample['parent_nodes']
        
        node_dict = {n['id']: n for n in nodes}
        
        # 验证parent nodes都存在
        for pid in parent_nodes:
            if pid not in node_dict:
                errors.append("Sample {}: Parent node {} 不存在".format(idx, pid))
                continue
        
        # 验证parent nodes都标记为喜欢
        for pid in parent_nodes:
            if pid in node_dict and not node_dict[pid]['likes_banana']:
                errors.append("Sample {}: Parent node {} 不喜欢香蕉".format(idx, pid))
        
        # 验证市政厅不喜欢香蕉
        if city_hall_id in node_dict and node_dict[city_hall_id]['likes_banana']:
            errors.append("Sample {}: 市政厅节点 {} 喜欢香蕉（应该不喜欢）".format(idx, city_hall_id))
        
        # 验证拓扑特定的规则
        if topo_type == 'cycle':
            errors.extend(validate_cycle(sample, idx))
        elif topo_type == 'chain':
            errors.extend(validate_chain(sample, idx))
        elif topo_type == 'tree':
            errors.extend(validate_tree(sample, idx))
    
    # 输出结果
    if errors:
        print("\n发现 {} 个错误:".format(len(errors)))
        for err in errors[:20]:
            print("  ✗ {}".format(err))
        if len(errors) > 20:
            print("  ... 还有 {} 个错误".format(len(errors) - 20))
        return False
    
    if warnings:
        print("\n发现 {} 个警告:".format(len(warnings)))
        for warn in warnings[:10]:
            print("  ⚠ {}".format(warn))
        if len(warnings) > 10:
            print("  ... 还有 {} 个警告".format(len(warnings) - 10))
    
    print("\n✓ 所有样本验证通过！")
    
    # 统计信息
    type_count = {}
    for sample in data:
        t = sample['type']
        type_count[t] = type_count.get(t, 0) + 1
    
    print("\n样本统计:")
    for t, count in sorted(type_count.items()):
        print("  {}: {} 个样本".format(t, count))
    
    return True


def validate_cycle(sample: Dict, idx: int) -> List[str]:
    """验证环的偏好规则"""
    errors = []
    nodes = sample['nodes']
    parent_nodes = sample['parent_nodes']
    
    person_nodes = [n for n in nodes if n['type'] == 'person']
    like_nodes = [n for n in person_nodes if n['likes_banana']]
    dislike_nodes = [n for n in person_nodes if not n['likes_banana']]
    
    if len(parent_nodes) == 1:
        # one_like: 只有parent node喜欢
        if len(like_nodes) != 1:
            errors.append("Sample {} (cycle): one_like场景应该只有1个喜欢，但实际有 {}".format(
                idx, len(like_nodes)))
    elif len(parent_nodes) == 2:
        # segment_like: 两个parent node之间的点都喜欢
        p1, p2 = sorted(parent_nodes)
        expected_range = list(range(p1, p2 + 1))
        
        # 检查parent nodes是否在两端
        if len(like_nodes) < 2:
            errors.append("Sample {} (cycle): segment_like场景至少需要2个喜欢".format(idx))
        else:
            min_like = min(n['id'] for n in like_nodes)
            max_like = max(n['id'] for n in like_nodes)
            
            # 检查所有在范围内的都喜欢
            for node in person_nodes:
                if min_like <= node['id'] <= max_like and not node['likes_banana']:
                    errors.append("Sample {} (cycle): 节点 {} 在范围内但不喜欢".format(idx, node['id']))
    else:
        errors.append("Sample {} (cycle): 不应该有 {} 个parent nodes".format(idx, len(parent_nodes)))
    
    return errors


def validate_chain(sample: Dict, idx: int) -> List[str]:
    """验证链的偏好规则"""
    errors = []
    nodes = sample['nodes']
    parent_nodes = sample['parent_nodes']
    
    if not parent_nodes:
        # 没有parent node，所有人都不应该喜欢
        for node in nodes:
            if node['type'] == 'person' and node['likes_banana']:
                errors.append("Sample {} (chain): 没有parent node但节点 {} 喜欢".format(idx, node['id']))
    else:
        # 找到第一个喜欢的parent node
        first_like = min(parent_nodes)
        
        # 从first_like开始的所有下游节点都应该喜欢
        for node in nodes:
            if node['type'] == 'person' and node['id'] >= first_like:
                if not node['likes_banana']:
                    errors.append("Sample {} (chain): 节点 {} 在下游但不喜欢".format(idx, node['id']))
            
            if node['type'] == 'person' and node['id'] < first_like:
                if node['likes_banana']:
                    errors.append("Sample {} (chain): 节点 {} 在上游但喜欢".format(idx, node['id']))
    
    return errors


def validate_tree(sample: Dict, idx: int) -> List[str]:
    """验证树的偏好规则"""
    errors = []
    nodes = sample['nodes']
    edges = sample['edges']
    parent_nodes = sample['parent_nodes']
    
    if not parent_nodes:
        # 没有parent node，所有人都不应该喜欢
        for node in nodes:
            if node['type'] == 'person' and node['likes_banana']:
                errors.append("Sample {} (tree): 没有parent node但节点 {} 喜欢".format(idx, node['id']))
    else:
        # 构建树结构
        from collections import defaultdict, deque
        
        children = defaultdict(list)
        for edge in edges:
            children[edge['source']].append(edge['target'])
        
        # 找到所有应该喜欢的节点（从parent nodes开始的下游）
        should_like = set(parent_nodes)
        queue = deque(parent_nodes)
        
        while queue:
            current = queue.popleft()
            for child in children[current]:
                if child not in should_like:
                    should_like.add(child)
                    queue.append(child)
        
        # 验证
        for node in nodes:
            if node['type'] == 'person':
                node_id = node['id']
                if node_id in should_like and not node['likes_banana']:
                    errors.append("Sample {} (tree): 节点 {} 在下游但不喜欢".format(idx, node_id))
                if node_id not in should_like and node['likes_banana']:
                    errors.append("Sample {} (tree): 节点 {} 不在下游但喜欢".format(idx, node_id))
    
    return errors


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("用法: python validate.py <data_file>")
        sys.exit(1)
    
    data_file = sys.argv[1]
    success = validate_data(data_file)
    sys.exit(0 if success else 1)
