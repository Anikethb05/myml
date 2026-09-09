from core.ops import *

class Tensor:
    def __init__(self,data,op=None,parents=(),requires_grad=False):
        self.data=data
        self.op=op
        self.parents=parents
        self.requires_grad=requires_grad
        self.grad=0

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
        result=negate(self.data)
        return Tensor(result,
                      op='neg',
                      parents=(self,))

    def __pow__(self,exponent):
        result=power(self.data,exponent)
        return Tensor(result,
                      op='pow',
                      parents=(self,exponent))

    def backward(self):
        if self.grad == 0:
            self.grad = 1

        match self.op:
            case 'mul':
                    left, right=self.parents
                    left.grad+=self.grad*right.data
                    right.grad+=self.grad*left.data

                    left.backward()
                    right.backward()
                    
            case 'add':
                    left,right=self.parents
                    left.grad+=self.grad
                    right.grad+=self.grad

                    left.backward()
                    right.backward()

            case 'sub':
                    left,right=self.parents
                    left.grad+=self.grad
                    right.grad-=self.grad

                    left.backward()
                    right.backward()

            case 'div':
                    left,right=self.parents
                    left.grad+=self.grad*(1/right.data)
                    right.grad-=self.grad*(left.data/right.data**2)

                    left.backward()
                    right.backward()

            case 'pow':
                    left,exponent=self.parents
                    left.grad+=self.grad*exponent*left.data**(exponent-1)

                    left.backward()

            case 'neg':
                    left=self.parents[0]
                    left.grad-=self.grad

                    left.backward()