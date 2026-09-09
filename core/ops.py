import numpy as np

def create_scalar(value,format):
    np_dtype=np.dtype(format)
    return np.array(value,dtype=np_dtype)

def create_vector(values,format):
    np_dtype=np.dtype(format)
    return np.array(values,dtype=np_dtype)

def create_matrix(values,format):
    np_dtype=np.dtype(format)
    return np.array(values,dtype=np_dtype)

def create_tensor(values,format):
    np_dtype=np.dtype(format)
    return np.array(values,dtype=np_dtype)

def get_shape(tensor):
    return tensor.shape

def get_dtype(tensor):
    return tensor.dtype

def get_ndim(tensor):
    return tensor.ndim

def add(a,b):
    return np.add(a,b)

def subtract(a,b):
    return np.subtract(a,b)

def multiply(a,b):
    return np.multiply(a,b)

def divide(a,b):
    return np.divide(a,b)

def negate(a):
    return np.negative(a)

def transpose(tensor):
    return np.transpose(tensor)

def power(a,exponent):
    return np.power(a,exponent)

def matmul(a,b):
    return np.matmul(a,b)

def dot(a,b):
    return np.dot(a,b)

def sum_(tensor, axis=None, keepdims=False):
    return np.sum(tensor,axis=axis,keepdims=keepdims)

def mean(tensor,axis=None,keepdims=False):
    return np.mean(tensor,axis=axis,keepdims=keepdims)

def min_(tensor,axis=None,keepdims=False):
    return np.min(tensor,axis=axis,keepdims=keepdims)

def max_(tensor,axis=None,keepdims=False):
    return np.max(tensor,axis=axis,keepdims=keepdims)

def reshape(tensor,new_shape):
    return np.reshape(tensor,new_shape)

def flatten(tensor):
    return np.ravel(tensor)

def squeeze(tensor,axis=None):
    return np.squeeze(tensor,axis=axis)

def unsqueeze(tensor,axis=None):
    return np.expand_dims(tensor,axis=axis)

def exp(a):
    return np.exp(a)

def log(a):
    return np.log(a)

def sqrt(a):
    return np.sqrt(a)

def abs_(a):
    return np.abs(a)

def maximum(a,b):
    return np.maximum(a,b)

def minimum(a,b):
    return np.minimum(a,b)

def zeros(shape,format):
    np_dtype=np.dtype(format)
    return np.zeros(shape,dtype=np_dtype)

def ones(shape,format):
    np_dtype=np.dtype(format)
    return np.ones(shape,dtype=np_dtype)

def random_uniform(shape,low,high,format):
    np_dtype=np.dtype(format)
    return np.random.uniform(low,high,shape,dtype=np_dtype)

def random_normal(shape,mean,std,format):
    np_dtype=np.dtype(format)
    return np.random.normal(mean,std,shape,dtype=format)

def logsumexp(x,axis=None,keepdims=True):
    m=max_(x,axis=None,keepdims=True)
    lse=m+log(sum_(exp(subtract(x,m)),axis=None,keepdims=True))
    return lse

def softmax(x,axis=-1):
    return exp(subtract(x,max_(x,axis=axis,keepdims=True)))/sum_(exp(subtract(x,max_(x,axis=axis,keepdims=True))),axis=axis,keepdims=True)

def finite_difference(f,x,epsilon=1e-3):
    if x.ndim==0:
        d=(f(x+epsilon)-f(x-epsilon))/(2*epsilon)
        return d
    
    d=zeros(get_shape(x),get_dtype(x))

    x_flat=flatten(x)
    d_flat=flatten(d)

    for i in range(x_flat.size):
        x_copy=x.copy()
        x_copy_flat=flatten(x_copy)

        x_copy_flat[i]+=epsilon
        plus=f(x_copy)

        x_copy_flat[i]-=2*epsilon
        minus=f(x_copy)

        d_flat[i]=(plus-minus)/(2*epsilon)

    return d
