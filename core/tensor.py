from operator import le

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

    def sqrt(self):
         result=sqrt(self.data)
         return Tensor(result,
                       op='sqrt',
                       parents=(self,),
                       requires_grad=self.requires_grad)

    def abs(self):
         result=abs_(self.data)
         return Tensor(result,
                       op='abs',
                       parents=(self,),
                       requires_grad=self.requires_grad)

    def sum(self,axis=None,keepdims=False):
        result=sum_(self.data,axis=axis,keepdims=keepdims)
        result=Tensor(result,
                    op='sum',
                    parents=(self,),
                    requires_grad=self.requires_grad)

        result.axis=axis
        result.keepdims=keepdims

        return result

    def mean(self,axis=None,keepdims=False):
         result=mean(self.data,axis=axis,keepdims=keepdims)
         result=Tensor(result,
                       op='mean',
                       parents=(self,),
                       requires_grad=self.requires_grad)

         result.axis=axis
         result.keepdims=keepdims

         return result

    def reshape(self,new_shape):
         result=reshape(self.data,new_shape)
         return Tensor(result,
                       op='reshape',
                       parents=(self,),
                       requires_grad=self.requires_grad)

    def transpose(self):
         result=transpose(self.data)
         return Tensor(result,
                       op='transpose',
                       parents=(self,),
                       requires_grad=self.requires_grad)

    def squeeze(self,axis=None):
         result=squeeze(self.data,axis=axis)
         result.axis=axis
         return Tensor(result,
                       op='squeeze',
                       parents=(self,),
                       requires_grad=self.requires_grad)

    def unsqueeze(self,axis=None):
         result=unsqueeze(self.data,axis=axis)
         result.axis=axis
         return Tensor(result,
                       op='unsqueeze',
                       parents=(self,),
                       requires_grad=self.requires_grad)

    def maximum(self,other):
         if not isinstance(other,Tensor):
            other=Tensor(other)
         result=maximum(self.data,other.data)
         return Tensor(result,
                       op='maximum',
                       parents=(self,other),
                       requires_grad=self.requires_grad or other.requires_grad)

    def minimum(self,other):
         if not isinstance(other,Tensor):
            other=Tensor(other)
         result=minimum(self.data,other.data)
         return Tensor(result,
                       op='minimum',
                       parents=(self,other),
                       requires_grad=self.requires_grad or other.requires_grad)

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

                case 'sqrt':
                      left=node.parents[0]
                      if left.requires_grad:
                            left.grad+=node.grad*(0.5/np.sqrt(left.data))

                case 'abs':
                      left=node.parents[0]
                      if left.requires_grad:
                            left.grad+=node.grad*np.sign(left.data)

                case 'maximum':
                      left,right=node.parents
                      if left.requires_grad:
                           left.grad+=unbroadcast(node.grad*(left.data>right.data), get_shape(left.data))
                      if right.requires_grad:
                           right.grad+=unbroadcast(node.grad*(left.data<right.data), get_shape(right.data))

                      if left.requires_grad and right.requires_grad:
                           mask=(left.data==right.data)
                           left.grad+=unbroadcast(node.grad*mask*0.5, get_shape(left.data))
                           right.grad+=unbroadcast(node.grad*mask*0.5, get_shape(right.data))

                case 'minimum':
                      left,right=node.parents
                      if left.requires_grad:
                             left.grad+=unbroadcast(node.grad*(left.data<right.data), get_shape(left.data))
                      if right.requires_grad:
                             right.grad+=unbroadcast(node.grad*(left.data>right.data), get_shape(right.data))

                      if left.requires_grad and right.requires_grad:
                            mask=(left.data==right.data)
                            left.grad+=unbroadcast(node.grad*mask*0.5, get_shape(left.data))
                            right.grad+=unbroadcast(node.grad*mask*0.5, get_shape(right.data))

                case 'sum':
                        left=node.parents[0]
                        axis=node.axis
                        keepdims=node.keepdims
                        
                        if left.requires_grad:
                            if axis is None:
                                left.grad+=multiply(node.grad,ones(get_shape(left.data),get_dtype(left.data)))

                            else:
                                if keepdims:
                                    grad=node.grad
                                else:
                                    l=list(get_shape(node.grad))
                                    l.insert(axis,1)
                                    new_shape=tuple(l)
                                    grad=reshape(node.grad,new_shape)
                                    
                                left.grad+=multiply(grad,ones(get_shape(left.data),get_dtype(left.data)))

                case 'mean':
                      left=node.parents[0]

                      if node.axis is None:
                           n=list(get_shape(left.data))
                           f=lambda x: np.prod(x) if len(x)>0 else 1
                           n=f(n)
                           left.grad+=multiply(node.grad,ones(get_shape(left.data),get_dtype(left.data)))/n

                      else:
                           axis=node.axis
                           n=list(get_shape(left.data))[axis]
                           if node.keepdims:
                                left.grad+=multiply(node.grad,ones(get_shape(left.data),get_dtype(left.data)))/n
                           else:
                                l=list(get_shape(node.grad))
                                l.insert(axis,1)
                                new_shape=tuple(l)
                                left.grad+=multiply(reshape(node.grad,new_shape),ones(get_shape(left.data),get_dtype(left.data)))/n

                case 'reshape':
                      left=node.parents[0]
                      if left.requires_grad:
                           left.grad+=reshape(node.grad,get_shape(left.data))

                case 'transpose':
                      left=node.parents[0]
                      if left.requires_grad:
                           left.grad+=transpose(node.grad)

                case 'squeeze':
                      left=node.parents[0]
                      if left.requires_grad:
                           left.grad+=unsqueeze(node.grad,node.axis)

                case 'unsqueeze':
                      left=node.parents[0]
                      if left.requires_grad:
                           left.grad+=squeeze(node.grad,node.axis)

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
    x.grad=zeros(get_shape(x.data), get_dtype(x.data)) # done to prevent accumulation of gradients from previous calls
    y=f(x)
    y.backward()
    auto_grad=x.grad

    difference = abs(numerical_grad - auto_grad)

    return np.max(difference) <= 1e-3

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

