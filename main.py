from core.tensor import *
from core.ops import *
import numpy as np

def f(x):
    return x**2

x = Tensor(create_scalar(2.0, format='float32'), requires_grad=True)

print(gradient_check(f, x))
