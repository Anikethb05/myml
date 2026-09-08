from core.ops import *

class Tensor:
    def __init__(self,data,op=None,parents=(),requires_grad=False):
        self.data=data
        self.op=op
        self.parents=parents
        self.requires_grad=requires_grad
        self.grad=None

    def __add__(self,other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        result=add(self.data,other.data)
        return Tensor(result,
                      op='add',
                      parents=(self,other))

    def __mul__(self,other):
        if not isinstance(other, Tensor):
                    other = Tensor(other)
        result=multiply(self.data,other.data)
        return Tensor(result,
                      op='mul',
                      parents=(self,other))

    def __sub__(self,other):
        if not isinstance(other, Tensor):
                    other = Tensor(other)
        result=subtract(self.data,other.data)
        return Tensor(result,
                      op='sub',
                      parents=(self,other))

    def __truediv__(self,other):
        if not isinstance(other, Tensor):
                    other = Tensor(other)
        result=divide(self.data,other.data)
        return Tensor(result,
                      op='div',
                      parents=(self,other))

    def __neg__(self):
        if not isinstance(other, Tensor):
                    other = Tensor(other)
        result=negate(self.data)
        return Tensor(result,
                      op='neg',
                      parents=(self,))

    def __pow__(self,exponent):
        if not isinstance(other, Tensor):
                    other = Tensor(other)
        result=power(self.data,exponent)
        return Tensor(result,
                      op='pow',
                      parents=(self,))

    def backward(self):
        self.grad=1