class Node:
    def __init__(self, tensor):
        self.id = id(tensor)
        self.op = tensor._op or 'input'
        self.data = round(tensor.data, 4)
        self.grad = round(tensor.grad, 4)

    def __repr__(self):
        return f"Node(op={self.op}, data={self.data}, grad={self.grad})"


class Graph:
    def __init__(self, output):
        self.nodes = {}
        self.edges = []
        self._build(output)

    def _build(self, tensor):
        if id(tensor) in self.nodes:
            return
        self.nodes[id(tensor)] = Node(tensor)
        for child in tensor._prev:
            self._build(child)
            self.edges.append((id(child), id(tensor)))
    def print(self):
        print(f"Graph: {len(self.nodes)} nodes, {len(self.edges)} edges\n")
        for node_id, node in self.nodes.items():
            print(f"  {node}")
        print()
        for src, dst in self.edges:
            src_node = self.nodes[src]
            dst_node = self.nodes[dst]
            print(f"  {src_node.op} → {dst_node.op}")

    def topo_sort(self):
        visited = set()
        order = []

        def visit(node_id):
            if node_id in visited:
                return
            if node_id not in self.nodes:
                return
            visited.add(node_id)
            for src, dst in self.edges:
                if dst == node_id and src in self.nodes:
                    visit(src)
            order.append(self.nodes[node_id])

        for node_id in self.nodes:
            visit(node_id)

        return order
    