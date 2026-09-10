from core.tensor import *
from core.ops import *
import numpy as np


# ============================================================
# 1. Scalar operations
# ============================================================

print("===== SCALAR TESTS =====")

x = Tensor(create_scalar(2.0, "float32"), requires_grad=True)

z = x ** 2
z.backward()

print("x.grad:", x.grad)
print("expected:", 4.0)
print()


# ============================================================
# 2. Scalar chain: log(exp(x^2))
# ============================================================

print("===== CHAIN RULE TEST =====")

x = Tensor(create_scalar(2.0, "float32"), requires_grad=True)

z = (x ** 2).exp().log()
z.backward()

print("x.grad:", x.grad)
print("expected:", 4.0)
print()


# ============================================================
# 3. Vector elementwise multiplication
# ============================================================

print("===== VECTOR MUL TEST =====")

x = Tensor(
    create_vector([1, 2, 3], "float32"),
    requires_grad=True
)

y = Tensor(
    create_vector([4, 5, 6], "float32"),
    requires_grad=True
)

z = x * y
z.sum().backward()

print("x.grad:", x.grad)
print("expected:", [4, 5, 6])

print("y.grad:", y.grad)
print("expected:", [1, 2, 3])
print()


# ============================================================
# 4. Broadcasting multiplication
# ============================================================

print("===== BROADCASTING MUL TEST =====")

x = Tensor(
    create_matrix([
        [1, 2, 3],
        [4, 5, 6]
    ], "float32"),
    requires_grad=True
)

b = Tensor(
    create_vector([10, 20, 30], "float32"),
    requires_grad=True
)

z = x * b
z.sum().backward()

print("x.grad:")
print(x.grad)

print("expected:")
print(np.array([
    [10, 20, 30],
    [10, 20, 30]
], dtype=np.float32))

print()

print("b.grad:")
print(b.grad)

print("expected:")
print(np.array([5, 7, 9], dtype=np.float32))
print()


# ============================================================
# 5. Broadcasting addition
# ============================================================

print("===== BROADCASTING ADD TEST =====")

x = Tensor(
    create_matrix([
        [1, 2, 3],
        [4, 5, 6]
    ], "float32"),
    requires_grad=True
)

b = Tensor(
    create_vector([10, 20, 30], "float32"),
    requires_grad=True
)

z = x + b
z.sum().backward()

print("x.grad:")
print(x.grad)

print("expected:")
print(np.ones((2, 3), dtype=np.float32))

print()

print("b.grad:")
print(b.grad)

print("expected:")
print(np.array([2, 2, 2], dtype=np.float32))
print()


# ============================================================
# 6. Broadcasting with dimension 1
# ============================================================

print("===== BROADCASTING (1,3) TEST =====")

x = Tensor(
    create_matrix([
        [1, 2, 3],
        [4, 5, 6]
    ], "float32"),
    requires_grad=True
)

b = Tensor(
    create_matrix([[10, 20, 30]], "float32"),
    requires_grad=True
)

z = x + b
z.sum().backward()

print("x.grad:")
print(x.grad)

print("expected:")
print(np.ones((2, 3), dtype=np.float32))

print()

print("b.grad:")
print(b.grad)

print("expected:")
print(np.array([[2, 2, 2]], dtype=np.float32))
print()


# ============================================================
# 7. Sum axis=None
# ============================================================

print("===== SUM axis=None TEST =====")

x = Tensor(
    create_matrix([
        [1, 2, 3],
        [4, 5, 6]
    ], "float32"),
    requires_grad=True
)

z = x.sum()
z.backward()

print("x.grad:")
print(x.grad)

print("expected:")
print(np.ones((2, 3), dtype=np.float32))
print()


# ============================================================
# 8. Sum axis=0
# ============================================================

print("===== SUM axis=0 TEST =====")

x = Tensor(
    create_matrix([
        [1, 2, 3],
        [4, 5, 6]
    ], "float32"),
    requires_grad=True
)

z = x.sum(axis=0)
z.sum().backward()

print("x.grad:")
print(x.grad)

print("expected:")
print(np.ones((2, 3), dtype=np.float32))
print()


# ============================================================
# 9. Sum axis=1
# ============================================================

print("===== SUM axis=1 TEST =====")

x = Tensor(
    create_matrix([
        [1, 2, 3],
        [4, 5, 6]
    ], "float32"),
    requires_grad=True
)

z = x.sum(axis=1)
z.sum().backward()

print("x.grad:")
print(x.grad)

print("expected:")
print(np.ones((2, 3), dtype=np.float32))
print()


# ============================================================
# 10. Gradient check: x^2
# ============================================================

print("===== GRADIENT CHECK: x^2 =====")

def f(x):
    return x ** 2


x = Tensor(
    create_scalar(2.0, "float32"),
    requires_grad=True
)

print("gradient check:", gradient_check(f, x))
print()


# ============================================================
# 11. Gradient check: log(exp(x^2))
# ============================================================

print("===== GRADIENT CHECK: log(exp(x^2)) =====")

def f(x):
    return np.log(np.exp(x ** 2)).sum()


x = Tensor(
    create_scalar(2.0, "float32"),
    requires_grad=True
)

print("gradient check:", gradient_check(f, x))
print()


# ============================================================
# 12. Vector gradient check
# ============================================================

print("===== VECTOR GRADIENT CHECK =====")

def f(x):
    return (x ** 2).sum()


x = Tensor(
    create_vector([1.0, 2.0, 3.0], "float32"),
    requires_grad=True
)

print("gradient check:", gradient_check(f, x))
print("autograd:", x.grad)
print("expected:", np.array([2, 4, 6], dtype=np.float32))
print()


# ============================================================
# 13. Matrix gradient check
# ============================================================

print("===== MATRIX GRADIENT CHECK =====")

def f(x):
    return (x ** 2).sum()


x = Tensor(
    create_matrix([
        [1.0, 2.0],
        [3.0, 4.0]
    ], "float32"),
    requires_grad=True
)

print("gradient check:", gradient_check(f, x))
print("autograd:")
print(x.grad)

print("expected:")
print(np.array([
    [2, 4],
    [6, 8]
], dtype=np.float32))
print()