from core.ops import *
import numpy as np

class Tensor:
    def __init__(self,data,op=None,parents=(),requires_grad=False):
        self.data=data
        self.op=op
        self.parents=parents
        self.requires_grad=requires_grad
        self.grad=zeros(get_shape(data), get_dtype(data))

    def __add__(self,other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        result=add(self.data,other.data)
        return Tensor(result,
                      op='add',
                      parents=(self,other),
                      requires_grad=self.requires_grad or other.requires_grad)

    def __mul__(self,other):
        if not isinstance(other, Tensor):
                    other = Tensor(other)
        result=multiply(self.data,other.data)
        return Tensor(result,
                      op='mul',
                      parents=(self,other),
                      requires_grad=self.requires_grad or other.requires_grad)

    def __sub__(self,other):
        if not isinstance(other, Tensor):
                    other = Tensor(other)
        result=subtract(self.data,other.data)
        return Tensor(result,
                      op='sub',
                      parents=(self,other),
                      requires_grad=self.requires_grad or other.requires_grad)

    def __truediv__(self,other):
        if not isinstance(other, Tensor):
                    other = Tensor(other)
        result=divide(self.data,other.data)
        return Tensor(result,
                      op='div',
                      parents=(self,other),
                      requires_grad=self.requires_grad or other.requires_grad)

    def __neg__(self):
        result=negate(self.data)
        return Tensor(result,
                      op='neg',
                      parents=(self,),
                      requires_grad=self.requires_grad)

    def __pow__(self,exponent):
        result=power(self.data,exponent)
        return Tensor(result,
                      op='pow',
                      parents=(self,exponent),
                      requires_grad=self.requires_grad)

    def log(self):
        result=np.log(self.data)
        return Tensor(result,
                    op='log',
                    parents=(self,),
                    requires_grad=self.requires_grad)

    def exp(self):
        result=np.exp(self.data)
        return Tensor(result,
                    op='exp',
                    parents=(self,),
                    requires_grad=self.requires_grad)

    def backward(self):
        self.grad = 1

        visited=set()
        topology=[]

        self.build_topology(visited,topology)

        topology.reverse()

        for node in topology:

            match node.op:
                case 'mul':
                        left, right=node.parents
                        if left.requires_grad:
                            left.grad+=unbroadcast(node.grad*right.data,get_shape(left.data))
                        if right.requires_grad:
                            right.grad+=unbroadcast(node.grad*left.data,get_shape(right.data))

                        # left.backward()
                        # right.backward()
                        
                case 'add':
                        left,right=node.parents
                        if left.requires_grad:
                            left.grad+=unbroadcast(node.grad,get_shape(left.data))
                        if right.requires_grad:
                            right.grad+=unbroadcast(node.grad,get_shape(right.data))

                        # left.backward()
                        # right.backward()

                case 'sub':
                        left,right=node.parents
                        if left.requires_grad:
                            left.grad+=unbroadcast(node.grad,get_shape(left.data))
                        if right.requires_grad:
                            right.grad-=unbroadcast(node.grad,get_shape(right.data))

                        # left.backward()
                        # right.backward()

                case 'div':
                        left,right=node.parents
                        if left.requires_grad:
                            left.grad+=unbroadcast(node.grad*(1/right.data),get_shape(left.data))
                        if right.requires_grad:
                            right.grad-=unbroadcast(node.grad*(left.data/right.data**2),get_shape(right.data))

                        # left.backward()
                        # right.backward()

                case 'pow':
                        left,exponent=node.parents
                        if left.requires_grad:
                            left.grad+=node.grad*exponent*left.data**(exponent-1)

                        # left.backward()

                case 'neg':
                        left=node.parents[0]
                        if left.requires_grad:
                            left.grad-=node.grad

                        # left.backward()
                
                case 'log':
                        left=node.parents[0]
                        if left.requires_grad:
                              left.grad+=node.grad*(1/left.data)

                        # left.backward()

                case 'exp':
                        left=node.parents[0]
                        if left.requires_grad:
                              left.grad+=node.grad*node.data

                        # left.backward()

    def build_topology(self,visited,topology):
        if visited is None:
                visited=set()

        if topology is None:
                topology=[]

        visited.add(self)

        for parent in self.parents:
                if parent not in visited \
                and type(parent) is Tensor:  # added to check if parent is a Tensor for pow
                    parent.build_topology(visited,topology)

        topology.append(self)
        

def gradient_check(f,x):
    numerical_grad=finite_difference(f,x.data)
    x.grad = 0 # done to prevent accumulation of gradients from previous calls
    y=f(x)
    y.backward()
    auto_grad=x.grad

    return abs(numerical_grad-auto_grad)<=1e-4

def unbroadcast(grad,shape):
    child_shape=get_shape(grad)

    a=get_ndim(grad)
    b=len(shape)

    while a>b:
        grad=sum_(grad,axis=0,keepdims=False)
        a-=1

    for i in range(len(shape)):
        if shape[i]==1:
            grad=sum_(grad,axis=i,keepdims=True)

    return grad