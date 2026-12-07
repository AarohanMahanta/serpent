# Serpent - ML Compiler & Runtime

A Python execution engine built from scratch. Starting as a bytecode interpreter and growing into a tensor engine, computation graph optimizer, and neural network compiler.

---

## Benchmark

```
Python tensor ops:   344ms   for 100,000 iterations   (3.45µs per call)
Compiled C output:   0.31ms  for 100,000 iterations   (0.003µs per call)

Speedup: 1112x
```

---

## Architecture

```
Layer 1: Bytecode Interpreter    ← complete
Layer 2: Tensor Engine           ← complete
Layer 3: Computation Graph       ← complete
Layer 4: Graph Optimizer         ← complete
Layer 5: C Codegen               ← complete
Layer 6: JIT Compilation         ← coming soon
```

---

## Layer 1 — Bytecode Interpreter

A Python bytecode virtual machine written from scratch. Takes any Python script, compiles it to bytecode using CPython's compiler, and executes it through a custom stack-based VM, replicating what CPython does internally.

### How it works

```
script.py (source code)
      ↓
compile()          — CPython turns source into bytecode
      ↓
bytecode           — sequence of opcodes and arguments
      ↓
VirtualMachine     — Serpent executes it instruction by instruction
      ↓
output
```

### What's implemented

- Stack-based virtual machine with a dynamic opcode dispatcher
- Frame system: each function call gets its own isolated stack and local variables
- Variables: local, global, and builtin name lookup
- Math operations: `+`, `-`, `*`, `/`, `%`, `**`
- Comparison operators: `<`, `<=`, `==`, `!=`, `>`, `>=`
- Control flow: `if`, `else`, `elif`
- Loops: `for` loops with iterators
- Functions: `def`, `return`, arguments, recursive calls
- Builtins: `print`, `range`, `iter`, `next`

### Usage

```bash
python3 run.py your_script.py
```

### Example

```python
# hello.py
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n - 1) + fibonacci(n - 2)

for i in range(10):
    print(fibonacci(i))
```

```bash
python3 run.py hello.py
0
1
1
2
3
5
8
13
21
34
```

### Implementation

The VM uses a dynamic dispatch pattern instead of a giant if/elif chain. Each opcode maps directly to a method:

```python
opcode_name = dis.opname[opcode]            # 100 -> "LOAD_CONST"
method = getattr(self, f"op_{opcode_name}") # finds op_LOAD_CONST
method(frame, arg)                          # executes it
```

### File structure

```
serpent/
├── interpreter/
│   └── vm.py       — VirtualMachine, Frame, Function classes
├── tests/
│   └── test_vm.py  — unit tests
└── run.py          — entry point
```

---

## Layer 2 — Tensor Engine

A scalar-valued automatic differentiation engine built from scratch. Every operation on a Tensor records how to compute its gradient, so calling `backward()` on any output automatically propagates gradients back through the entire computation — no PyTorch, no NumPy.

### How it works

```
forward pass:   x → [*] → [+] → [tanh] → output
                    records _backward at each step

backward pass:  x ← [*] ← [+] ← [tanh] ← output.grad = 1.0
                    chains _backward functions in reverse
```

### What's implemented

- `Tensor` class with `data` and `grad`
- Operations with automatic gradient tracking: `+`, `-`, `*`, `/`, `**`
- Activation functions: ReLU, tanh
- `backward()` — topological sort of the computation graph, reverse-mode autodiff
- `Neuron`, `Layer`, `MLP` classes for building neural networks
- Training loop with gradient descent

### Example

```python
from tensor.tensor import Tensor, MLP

model = MLP(3, [4, 4, 1])
# ... training loop ...
```

```
step 0:  loss = 5.2788
step 10: loss = 0.3966
step 20: loss = 0.1106
step 30: loss = 0.0577
step 40: loss = 0.0377

final predictions:
  target:   1.0  predicted: 0.9461
  target:  -1.0  predicted: -0.9023
  target:  -1.0  predicted: -0.9274
  target:   1.0  predicted: 0.9014
```

### File structure

```
serpent/
├── tensor/
│   └── tensor.py   — Tensor, Neuron, Layer, MLP classes
└── train.py        — training loop
```

---

## Layer 3 — Computation Graph

Makes the implicit graph built by the tensor engine explicit and inspectable. Walks backwards through tensor connections to build a structured node/edge graph that can be printed, traversed, and handed to the optimizer.

### What's implemented

- `Node` class — wraps each tensor with its op, data, and grad
- `Graph` class — walks `_prev` links to build node/edge lists
- `topo_sort()` — returns nodes in execution order, inputs first

### Example

```python
from tensor.tensor import Tensor
from graph.graph import Graph

x = Tensor(2.0)
w = Tensor(3.0)
b = Tensor(1.0)
output = (x * w + b).tanh()

g = Graph(output)
g.print()
```

```
Graph: 6 nodes, 5 edges

  Node(op=input, data=2.0,  grad=0.0)
  Node(op=input, data=3.0,  grad=0.0)
  Node(op=mul,   data=6.0,  grad=0.0)
  Node(op=input, data=1.0,  grad=0.0)
  Node(op=add,   data=7.0,  grad=0.0)
  Node(op=tanh,  data=1.0,  grad=0.0)

Execution order:
  input → mul → add → tanh
```

### File structure

```
serpent/
├── graph/
│   └── graph.py    — Node, Graph, topo_sort
```

---

## Layer 4 — Graph Optimizer

Walks the computation graph and applies optimization passes before codegen. Each pass reduces the number of operations the compiled code needs to execute.

### What's implemented

- **Constant folding** — precompute results when all inputs are constants
- **Dead node elimination** — remove nodes whose output is never used
- **Operator fusion** — merge consecutive ops into a single fused kernel (`mul+add`, `add+tanh`, `mul+tanh`)

### Example

```
Before: 6 nodes
[optimizer] constant folding:       1 nodes folded
[optimizer] dead node elimination:  0 nodes removed
[optimizer] operator fusion:        1 ops fused
After: 5 nodes
```

### File structure

```
serpent/
├── graph/
│   ├── graph.py        — Node, Graph, topo_sort
│   └── optimizer.py    — Optimizer with folding, elimination, fusion
```

---

## Layer 5 — C Codegen

Walks the optimized graph in topological order and emits a C function for each node. Compiles the generated code with `gcc -O3` and benchmarks it against the Python version.

### How it works

```
optimized graph
      ↓
Codegen walks topo_sort()
      ↓
emits output.c
      ↓
gcc -O3 compiles it
      ↓
compiled binary runs 1112x faster
```

### Generated code

```c
#include <math.h>
#include <stdio.h>

float forward(float x, float w, float b) {
    float mul = x * w;
    float result = tanh(mul + b);
    return result;
}

int main() {
    printf("%f\n", forward(2.0, 3.0, 1.0));
    return 0;
}
```

### Benchmark

```
Python:   344.83ms for 100,000 iterations  (3.45µs/call)
Compiled:   0.31ms for 100,000 iterations  (0.003µs/call)

Speedup: 1112x
```

### File structure

```
serpent/
├── graph/
│   ├── graph.py        — Node, Graph, topo_sort
│   ├── optimizer.py    — Optimizer
│   └── codegen.py      — Codegen, C emission, gcc compilation
└── benchmark.py        — Python vs compiled benchmark
```

---

## What's next

Layer 6 instruments the bytecode interpreter to detect hot functions — those called repeatedly during execution — and automatically compiles them through the codegen pipeline at runtime, without the user changing any code.

---

*Built as a ground-up reimplementation of the Python + ML infrastructure stack.*
