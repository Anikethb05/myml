from core.tensor import Tensor
from core.ops import *
import numpy as np

x = Tensor(2.0, requires_grad=True)
y = x * 3

y.backward()

print(y.grad == 1)