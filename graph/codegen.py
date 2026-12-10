import ctypes
import subprocess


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
                lines.append("    float mul = x * w;")
            elif node.op == 'add':
                lines.append("    float add = mul + b;")
            elif node.op == 'tanh':
                lines.append("    float result = tanh(add);")
            elif node.op == 'fused_add_tanh':
                lines.append("    float mul = x * w;")
                lines.append("    float result = tanh(mul + b);")
            elif node.op == 'fused_mul_add':
                lines.append("    float result = x * w + b;")
            elif node.op == 'fused_mul_tanh':
                lines.append("    float result = tanh(x * w);")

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


def compile_tensor_fn(output, args, name="jit_fn"):
    order, seen = [], set()

    def visit(t):
        if id(t) in seen:
            return
        seen.add(id(t))
        for c in t._prev:
            visit(c)
        order.append(t)

    visit(output)

    arg_index = {id(a): i for i, a in enumerate(args)}
    names = {}
    lines = []

    for i, t in enumerate(order):
        v = f"v{i}"
        names[id(t)] = v
        if id(t) in arg_index:
            lines.append(f"    double {v} = a{arg_index[id(t)]};")
        elif t._op == '':
            lines.append(f"    double {v} = {t.data!r};")
        else:
            ops = list(t._prev)
            if len(ops) == 1 and t._op in ('add', 'mul'):
                ops = ops * 2
            o = [names[id(c)] for c in ops]
            if t._op == 'add':
                lines.append(f"    double {v} = {o[0]} + {o[1]};")
            elif t._op == 'mul':
                lines.append(f"    double {v} = {o[0]} * {o[1]};")
            elif t._op == 'tanh':
                lines.append(f"    double {v} = tanh({o[0]});")
            elif t._op == 'relu':
                lines.append(f"    double {v} = fmax(0.0, {o[0]});")
            else:
                raise NotImplementedError(f"codegen: op '{t._op}' not supported")

    params = ", ".join(f"double a{i}" for i in range(len(args)))
    src = "#include <math.h>\n"
    src += f"double {name}({params}) {{\n"
    src += "\n".join(lines)
    src += f"\n    return {names[id(output)]};\n}}\n"

    with open(f"{name}.c", "w") as f:
        f.write(src)

    subprocess.run(
        ["gcc", "-O3", "-shared", "-fPIC", "-o", f"{name}.so", f"{name}.c", "-lm"],
        check=True,
    )

    lib = ctypes.CDLL(f"./{name}.so")
    fn = getattr(lib, name)
    fn.restype = ctypes.c_double
    fn.argtypes = [ctypes.c_double] * len(args)
    return fn