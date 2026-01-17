import networkx as nx

class TopologyGraph:
    def __init__(self):
        self.G = nx.Graph()
        self.person_nodes = []
        self.anchor_nodes = []

    def add_person(self, pid: str, attrs: dict = None):
        self.G.add_node(pid, ntype="Person", **(attrs or {}))
        self.person_nodes.append(pid)

    def add_anchor(self, aid: str):
        self.G.add_node(aid, ntype="Anchor")
        self.anchor_nodes.append(aid)

    def add_adjacent(self, u: str, v: str):
        self.G.add_edge(u, v, etype="adjacent")

    def graph(self):
        return self.G
