from src.graph.graph_builder import TopologyGraph
from src.graph.topology_features import TopologyFeatureExtractor
from src.graph.region_builder import RegionBuilder

def main():
    graph = TopologyGraph()
    graph.add_anchor("city_hall")

    for i in range(20):
        graph.add_person(f"p{i}")

    for i in range(19):
        graph.add_adjacent(f"p{i}", f"p{i+1}")

    extractor = TopologyFeatureExtractor(graph.graph(), "city_hall")
    topo_features = extractor.extract()

    region_builder = RegionBuilder(num_regions=4)
    region_features = region_builder.build(topo_features)

    print("Example person feature:")
    print(topo_features["p5"])
    print("Region membership:")
    print(region_features["p5"])

if __name__ == "__main__":
    main()
