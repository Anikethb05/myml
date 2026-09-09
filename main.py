from core.tensor import Tensor
from core.ops import *
import numpy as np

x = Tensor(2.0, requires_grad=True)

a = x * 3
b = x * 4
z = a + b

z.backward()

print(x.grad)