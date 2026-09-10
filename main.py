from core.tensor import *
from core.ops import *

x = Tensor(
    create_matrix([[1, 2, 3],
                   [4, 5, 6]], "float32"),
    requires_grad=True
)

b = Tensor(
    create_vector([10, 20, 30], "float32"),
    requires_grad=True
)

z = x * b
z.backward()

print("x.grad:")
print(x.grad)

print("b.grad:")
print(b.grad)