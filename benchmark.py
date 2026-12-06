import time
import subprocess
from tensor.tensor import Tensor
from graph.graph import Graph
from graph.optimizer import Optimizer

N = 100000

# Python benchmark
def python_forward(x, w, b):
    return (Tensor(x) * Tensor(w) + Tensor(b)).tanh()

start = time.time()
for i in range(N):
    python_forward(2.0 + i*0.00001, 3.0, 1.0)
python_time = time.time() - start
print(f"Python:   {python_time*1000:.2f}ms for {N} iterations")
print(f"Python:   {python_time/N*1e6:.3f}us per call")

# Compiled benchmark
c_code = f"""
#include <math.h>
#include <stdio.h>
#include <time.h>

float forward(float x, float w, float b) {{
    float mul = x * w;
    float result = tanhf(mul + b);
    return result;
}}

int main() {{
    int N = {N};
    float result = 0;
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (int i = 0; i < N; i++) {{
        result += forward(2.0f + i*0.00001f, 3.0f, 1.0f);
    }}
    clock_gettime(CLOCK_MONOTONIC, &end);
    double ms = (end.tv_sec - start.tv_sec)*1000.0 + (end.tv_nsec - start.tv_nsec)/1e6;
    printf("Compiled: %.2fms for {N} iterations\\n", ms);
    printf("Compiled: %.4fus per call\\n", ms*1000.0/{N}.0);
    printf("Result:   %f\\n", result / N);
    return 0;
}}
"""

with open("bench.c", "w") as f:
    f.write(c_code)

subprocess.run(["gcc", "-O3", "-o", "bench", "bench.c", "-lm"], check=True)
result = subprocess.run(["./bench"], capture_output=True, text=True)
print(result.stdout.strip())

lines = result.stdout.strip().split("\n")
compiled_ms = float(lines[0].split()[1].replace("ms", ""))
python_ms = python_time * 1000
print(f"\nSpeedup:  {python_ms/compiled_ms:.0f}x")