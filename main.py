from core.tensor import *
from core.ops import *

x = Tensor(
    create_matrix([[1, 2, 3], [4, 5, 6]], format='float32'),
    requires_grad=True
)

grad = create_matrix(
    [[1, 2, 3], [4, 5, 6]],
    format='float32'
)

result = unbroadcast(grad, (3,))

print(result)
print(result.shape)