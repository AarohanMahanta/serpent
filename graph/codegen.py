import subprocess
import os

class Codegen:
    def __init__(self, graph):
        self.graph = graph

    def emit(self):
        lines = []
        lines.append("#include <math.h>")
        lines.append("#include <stdio.h>")
        lines.append("")
        lines.append("float forward(float x, float w, float b) {")

        for node in self.graph.topo_sort():
            if node.op == 'input':
                continue
            elif node.op == 'mul':
                lines.append(f"    float mul = x * w;")
            elif node.op == 'add':
                lines.append(f"    float add = mul + b;")
            elif node.op == 'tanh':
                lines.append(f"    float result = tanh(add);")
            elif node.op == 'fused_add_tanh':
                lines.append(f"    float mul = x * w;")
                lines.append(f"    float result = tanh(mul + b);")
            elif node.op == 'fused_mul_add':
                lines.append(f"    float result = x * w + b;")
            elif node.op == 'fused_mul_tanh':
                lines.append(f"    float result = tanh(x * w);")

        lines.append("    return result;")
        lines.append("}")
        lines.append("")
        lines.append("int main() {")
        lines.append("    printf(\"%f\\n\", forward(2.0, 3.0, 1.0));")
        lines.append("    return 0;")
        lines.append("}")

        return "\n".join(lines)

    def compile(self, output_path="output"):
        code = self.emit()

        src_path = output_path + ".c"
        with open(src_path, "w") as f:
            f.write(code)

        print(f"[codegen] emitted {src_path}")
        print("[codegen] generated code:")
        print(code)

        result = subprocess.run(
            ["gcc", "-O3", "-o", output_path, src_path, "-lm"],
            capture_output=True, text=True
        )

        if result.returncode != 0:
            print("[codegen] compilation failed:")
            print(result.stderr)
            return False

        print(f"[codegen] compiled successfully → {output_path}")
        return True

    def run(self, output_path="output"):
        result = subprocess.run([f"./{output_path}"], capture_output=True, text=True)
        print(f"[codegen] output: {result.stdout.strip()}")
        return result.stdout.strip()
