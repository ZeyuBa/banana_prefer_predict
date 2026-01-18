import networkx as nx
import json

class TopologyGraph:
    def __init__(self):
        self.G = nx.Graph()
        self.person_nodes = []
        self.banana_id = 'banana'

    def add_person(self, pid: str, attrs: dict | None = None):
        self.G.add_node(pid, ntype="Person", **(attrs or {}))
        self.person_nodes.append(pid)

    def add_fruit(self, fid: str, attrs: dict | None = None):
        self.G.add_node(fid, ntype="Fruit", **(attrs or {}))

    def add_edge(self, u: str, v: str, etype: str = "likes"):
        self.G.add_edge(u, v, etype=etype)
        
    def graph(self):
        return self.G

    @staticmethod
    def from_json(graph_data):
        """
        Create TopologyGraph from JSON data.
        
        Args:
            graph_data: dict containing 'nodes', 'edges', 'parent_nodes', and 'type'
            
        Returns:
            TopologyGraph instance with banana node added
        """
        tg = TopologyGraph()
        
        graph_type = graph_data.get('type', 'unknown')
        tg.G.graph['type'] = graph_type
        
        for node in graph_data.get('nodes', []):
            attrs = {
                'likes_banana': node.get('likes_banana', False),
                'is_city_hall': node.get('is_city_hall', False),
                'suffix': node.get('suffix', '')
            }
            tg.add_person(node['id'], attrs)
        
        for edge in graph_data.get('edges', []):
            tg.add_edge(edge['source'], edge['target'], etype='adjacent')
        
        tg.add_fruit('banana', {'name': 'banana'})
        
        parent_nodes = graph_data.get('parent_nodes', [])
        for parent_id in parent_nodes:
            if parent_id in tg.G:
                tg.add_edge(parent_id, 'banana', etype='likes')
        
        return tg, parent_nodes

    @staticmethod
    def load_graphs_from_json(json_path):
        """
        Load multiple graphs from JSON file.
        
        Args:
            json_path: Path to JSON file containing array of graph data
            
        Returns:
            List of (TopologyGraph, parent_nodes) tuples
        """
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        print(f"  📄 Loaded JSON with {len(data)} graph entries")
        
        graphs = []
        for graph_data in data:
            tg, parent_nodes = TopologyGraph.from_json(graph_data)
            graphs.append((tg, parent_nodes))
        
        return graphs
