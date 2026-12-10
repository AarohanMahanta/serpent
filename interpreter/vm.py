from tensor.tensor import Tensor
from graph.codegen import compile_tensor_fn
from ast import arg
import dis
import builtins


class Frame:
    def __init__(self, code, local_vars=None):
        self.code = code
        self.stack = []
        self.local_vars = local_vars or {}
        self.i = 0
        self.return_value = None


class Function:
    def __init__(self, name, code, vm):
        self.name = name
        self.code = code
        self.vm = vm


    def __call__(self, *args):
        arg_names = self.code.co_varnames[:self.code.co_argcount]
        local_vars = dict(zip(arg_names, args))
        frame = Frame(self.code, local_vars)
        return self.vm.run_frame(frame)


class VirtualMachine:
    def __init__(self):
        self.frames = []
        self.variables = {}
        self.call_counts = {}
        self.compiled_functions = {}
        self.jit_attempted = set()
        self.tracing = False
        self.JIT_THRESHOLD = 100

    def run(self, code):
        frame = Frame(code)
        return self.run_frame(frame)

    def run_frame(self, frame):
        self.frames.append(frame)
        instructions = list(frame.code.co_code)

        while frame.i < len(instructions):
            opcode = instructions[frame.i]
            arg = instructions[frame.i + 1]
            frame.i += 2

            opcode_name = dis.opname[opcode]
            method = getattr(self, f"op_{opcode_name}", None)

            if method is None:
                raise NotImplementedError(f"Opcode {opcode_name} not implemented")

            result = method(frame, arg)

            if result == "return":
                self.frames.pop()
                return frame.return_value

        self.frames.pop()

    def op_LOAD_CONST(self, frame, arg):
        frame.stack.append(frame.code.co_consts[arg])

    def op_STORE_NAME(self, frame, arg):
        name = frame.code.co_names[arg]
        self.variables[name] = frame.stack.pop()

    def op_LOAD_NAME(self, frame, arg):
        name = frame.code.co_names[arg]
        if name in frame.local_vars:
            frame.stack.append(frame.local_vars[name])
        elif name in self.variables:
            frame.stack.append(self.variables[name])
        elif hasattr(builtins, name):
            frame.stack.append(getattr(builtins, name))
        else:
            raise NameError(f"name '{name}' is not defined")

    def op_LOAD_FAST(self, frame, arg):
        name = frame.code.co_varnames[arg]
        frame.stack.append(frame.local_vars[name])

    def op_STORE_FAST(self, frame, arg):
        name = frame.code.co_varnames[arg]
        frame.local_vars[name] = frame.stack.pop()

    def op_LOAD_GLOBAL(self, frame, arg):
        name = frame.code.co_names[arg]
        if name in self.variables:
            frame.stack.append(self.variables[name])
        elif hasattr(builtins, name):
            frame.stack.append(getattr(builtins, name))
        else:
            raise NameError(f"global name '{name}' is not defined")

    def op_POP_TOP(self, frame, arg):
        frame.stack.pop()

    def op_RETURN_VALUE(self, frame, arg):
        frame.return_value = frame.stack.pop() if frame.stack else None
        return "return"

    def op_CALL_FUNCTION(self, frame, arg):
        args = []
        for _ in range(arg):
            args.insert(0, frame.stack.pop())
        func = frame.stack.pop()

        if isinstance(func, Function) and not self.tracing:
            name = func.name
            self.call_counts[name] = self.call_counts.get(name, 0) + 1

            if name not in self.jit_attempted and self.call_counts[name] >= self.JIT_THRESHOLD:
                self.jit_attempted.add(name)
                self.try_jit(func)

            compiled = self.compiled_functions.get(name)
            if (compiled is not None
                    and len(args) == func.code.co_argcount
                    and all(isinstance(a, (int, float)) and not isinstance(a, bool) for a in args)):
                frame.stack.append(compiled(*args))
                return

        frame.stack.append(func(*args))

    def try_jit(self, func):
        print(f"[jit] '{func.name}' is hot, tracing...")
        depth = len(self.frames)
        inputs = [Tensor(0.0) for _ in range(func.code.co_argcount)]
        self.tracing = True
        try:
            out = func(*inputs)
            if not isinstance(out, Tensor):
                raise TypeError("function did not return a Tensor")
            fn = compile_tensor_fn(out, inputs, f"jit_{func.name}")
            self.compiled_functions[func.name] = fn
            print(f"[jit] '{func.name}' compiled to native code")
        except Exception as e:
            print(f"[jit] '{func.name}' not compilable ({type(e).__name__}), staying interpreted")
        finally:
            self.tracing = False
            del self.frames[depth:]

    def op_MAKE_FUNCTION(self, frame, arg):
        name = frame.stack.pop()
        code = frame.stack.pop()
        frame.stack.append(Function(name, code, self))

    def op_BINARY_ADD(self, frame, arg):
        right = frame.stack.pop()
        left = frame.stack.pop()
        frame.stack.append(left + right)

    def op_BINARY_SUBTRACT(self, frame, arg):
        right = frame.stack.pop()
        left = frame.stack.pop()
        frame.stack.append(left - right)

    def op_BINARY_MULTIPLY(self, frame, arg):
        right = frame.stack.pop()
        left = frame.stack.pop()
        frame.stack.append(left * right)

    def op_BINARY_TRUE_DIVIDE(self, frame, arg):
        right = frame.stack.pop()
        left = frame.stack.pop()
        frame.stack.append(left / right)

    def op_BINARY_MODULO(self, frame, arg):
        right = frame.stack.pop()
        left = frame.stack.pop()
        frame.stack.append(left % right)

    def op_BINARY_POWER(self, frame, arg):
        right = frame.stack.pop()
        left = frame.stack.pop()
        frame.stack.append(left ** right)

    def op_COMPARE_OP(self, frame, arg):
        ops = {
            '<':  lambda a, b: a < b,
            '<=': lambda a, b: a <= b,
            '==': lambda a, b: a == b,
            '!=': lambda a, b: a != b,
            '>':  lambda a, b: a > b,
            '>=': lambda a, b: a >= b,
        }
        right = frame.stack.pop()
        left = frame.stack.pop()
        op = dis.cmp_op[arg]
        frame.stack.append(ops[op](left, right))

    def op_POP_JUMP_IF_FALSE(self, frame, arg):
        val = frame.stack.pop()
        if not val:
            frame.i = arg

    def op_POP_JUMP_IF_TRUE(self, frame, arg):
        val = frame.stack.pop()
        if val:
            frame.i = arg

    def op_JUMP_FORWARD(self, frame, arg):
        frame.i += arg

    def op_JUMP_ABSOLUTE(self, frame, arg):
        frame.i = arg

    def op_GET_ITER(self, frame, arg):
        frame.stack.append(iter(frame.stack.pop()))

    def op_FOR_ITER(self, frame, arg):
        iterator = frame.stack[-1]
        try:
            frame.stack.append(next(iterator))
        except StopIteration:
            frame.stack.pop()
            frame.i += arg