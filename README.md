# Serpent - ML Compiler & Runtime
 
A Python execution engine built from scratch. It starts as a bytecode interpreter and grows into a tensor engine, computation graph optimizer, C code generator, and function-level JIT.
 
---
 
## Benchmarks
 
Two different measurements, reported separately because they answer different questions.
 
```
1. Compiled C vs. interpreted Tensor ops (Layer 5)
   Python Tensor ops:   344.83ms for 100,000 calls   (3.45µs/call)
   Compiled C (-O3):      0.31ms for 100,000 calls   (0.003µs/call)
   Speedup: 1112x
 
2. JIT on a hot function inside the VM loop (Layer 6)
   JIT off:  1691ms
   JIT on:   1359ms   (includes the one-time gcc compile)
   Speedup: 1.2x
```
 
**How to read these.** Benchmark 1 compares a bare compiled function against the same expression built from Python `Tensor` objects, which carry gradient-tracking overhead on every call. It shows what compilation removes in that setting. Benchmark 2 compiles one function inside a loop that still runs through the Python-in-Python VM, so the interpreter overhead of the loop dominates and the gain is small (Amdahl's law). Compiling the hot loop itself is the next step (see What's next).
 
---
 
## Architecture
 
```
Layer 1: Bytecode Interpreter    - complete
Layer 2: Tensor Engine           - complete
Layer 3: Computation Graph       - complete
Layer 4: Graph Optimizer         - complete
Layer 5: C Codegen               - complete
Layer 6: Function-level JIT      - complete
Layer 6b: Loop compilation       - planned
```
 
---
 
## Layer 1 - Bytecode Interpreter
 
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
 
A scalar-valued automatic differentiation engine built from scratch. Every operation on a Tensor records how to compute its gradient, so calling `backward()` on any output automatically propagates gradients back through the entire computation. No PyTorch, no NumPy.
 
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
 
Walks the computation graph and applies optimization passes before codegen.
 
### What's implemented
 
- **Constant folding** — marks nodes whose inputs are all constants
- **Dead node elimination** — removes nodes that are unreachable from the output
- **Operator fusion** — merges consecutive ops into a single fused op (`mul+add`, `add+tanh`, `mul+tanh`)
 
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
 
Walks the computation graph in topological order and emits C, compiled with `gcc -O3`. There are two paths:
 
- `Codegen` — emits a fixed `forward(x, w, b)` kernel from the optimized graph (used for Benchmark 1)
- `compile_tensor_fn` — general path: traces any scalar Tensor expression made of `+`, `*`, `tanh`, `relu`, emits a C function, builds it into a shared library, and loads it with `ctypes` so Python can call it on new inputs
 
### Generated code
 
```c
#include <math.h>
#include <stdio.h>
 
float forward(float x, float w, float b) {
    float mul = x * w;
    float result = tanh(mul + b);
    return result;
}
```
 
### File structure
 
```
serpent/
├── graph/
│   ├── graph.py        — Node, Graph, topo_sort
│   ├── optimizer.py    — Optimizer
│   └── codegen.py      — Codegen, compile_tensor_fn
└── benchmark.py        — Python vs compiled benchmark
```
 
---
 
## Layer 6 — Function-level JIT
 
The VM counts calls per function. When a function reaches 100 calls it is traced, compiled to native code, and swapped in, without any change to the user's script.
 
### How it works
 
```
CALL_FUNCTION executes → VM increments call count for the function
      ↓
count reaches 100 → function is "hot"
      ↓
VM calls it with Tensor arguments → operations build a graph instead of computing numbers
      ↓
compile_tensor_fn emits C → gcc -O3 -shared → .so
      ↓
loaded with ctypes → later calls with numeric arguments run the native version
```
 
If a function cannot be compiled, it stays interpreted and the program behaves exactly as before.
 
### Example
 
```python
# hot.py
def add(x, y):
    return x + y
 
def clamp(x):
    if x > 5:
        return 5
    return x
 
total = 0
for i in range(200):
    total = add(total, i)
    clamp(i)
 
print(total)
```
 
```
[jit] 'add' is hot, tracing...
[jit] 'add' compiled to native code
[jit] 'clamp' is hot, tracing...
[jit] 'clamp' not compilable (TypeError), staying interpreted
19900.0
```
 
`clamp` is rejected on purpose: it branches on its input, so a single trace would capture only one branch and the compiled version would be wrong.
 
### Correctness
 
`benchmark_jit.py` runs the same program with the JIT off and on and asserts the results match.
 
```
[jit] 'f' is hot, tracing...
[jit] 'f' compiled to native code
JIT off: 1691ms   result=2666676666850000.0
JIT on:  1359ms   result=2666676666850000.0
Speedup: 1.2x
Results match.
```
 
### Limitations
 
- Numeric arguments only; supported ops are `+`, `*`, `tanh`, `relu`
- Functions that branch on their inputs are not compilable (no guards or side exits)
- Compiled functions compute in doubles, so integer results come back as floats
- The JIT path does not run the graph optimizer yet
- Only the function body is compiled. The surrounding loop still runs in the VM, and each call crosses into C through `ctypes`, which is why the speedup is 1.2x
 
### File structure
 
```
serpent/
├── interpreter/
│   └── vm.py              — call counting, tracing, JIT dispatch
├── graph/
│   └── codegen.py         — compile_tensor_fn
└── benchmark_jit.py       — JIT on vs off, with correctness check
```
 
---
 
## What's next
 
**Layer 6b: loop compilation.** Compile the hot loop instead of just the hot function, so the whole loop body runs natively and only the entry and exit cross back into Python. This needs guards for the loop variable and stop condition, and it is the step that should close the gap between the 1.2x JIT result and the 1112x compiled-C result.
 
Other extensions: type specialization to keep integers as integers, guards and side exits for branching functions, and running the optimizer on traced graphs.
 
---
 
*Built as a ground-up reimplementation of the Python + ML infrastructure stack.*
 
