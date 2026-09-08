import numpy as np

from core.ops import (
    create_scalar,
    create_vector,
    create_matrix,
    create_tensor,
    get_shape,
    get_dtype,
    get_ndim,
    add,
    subtract,
    multiply,
    divide,
    negate,
    power,
    matmul,
    transpose,
    dot,
    sum_,
    mean,
    min_,
    max_,
    reshape,
    flatten,
    squeeze,
    unsqueeze,
    exp,
    log,
    sqrt,
    abs_,
    maximum,
    minimum,
    softmax,
)


# -------------------------
# Array creation
# -------------------------

def test_array_creation():

    x = create_scalar(5, "float32")
    assert x.shape == ()
    assert x.dtype == np.float32
    assert x.ndim == 0

    x = create_vector([1, 2, 3], "float32")
    assert x.shape == (3,)
    assert x.dtype == np.float32
    assert x.ndim == 1

    x = create_matrix([[1, 2], [3, 4]], "float32")
    assert x.shape == (2, 2)
    assert x.dtype == np.float32
    assert x.ndim == 2

    x = create_tensor(
        [[[1, 2], [3, 4]], [[5, 6], [7, 8]]],
        "float32"
    )
    assert x.shape == (2, 2, 2)
    assert x.dtype == np.float32
    assert x.ndim == 3


# -------------------------
# Element-wise operations
# -------------------------

def test_elementwise():

    a = np.array([1, 2, 3])
    b = np.array([4, 5, 6])

    assert np.array_equal(add(a, b), np.add(a, b))
    assert np.array_equal(subtract(a, b), np.subtract(a, b))
    assert np.array_equal(multiply(a, b), np.multiply(a, b))
    assert np.array_equal(divide(a, b), np.divide(a, b))
    assert np.array_equal(negate(a), np.negative(a))
    assert np.array_equal(power(a, 2), np.power(a, 2))


# -------------------------
# Broadcasting
# -------------------------

def test_broadcasting():

    a = np.array([
        [1, 2, 3],
        [4, 5, 6]
    ])

    b = np.array([10, 20, 30])

    assert np.array_equal(add(a, b), a + b)
    assert np.array_equal(subtract(a, b), a - b)
    assert np.array_equal(multiply(a, b), a * b)
    assert np.array_equal(divide(a, b), a / b)


# -------------------------
# Matrix operations
# -------------------------

def test_matrix_operations():

    a = np.array([
        [1, 2],
        [3, 4]
    ])

    b = np.array([
        [5, 6],
        [7, 8]
    ])

    assert np.array_equal(matmul(a, b), a @ b)
    assert np.array_equal(dot(a, b), np.dot(a, b))
    assert np.array_equal(transpose(a), a.T)


# -------------------------
# Reductions
# -------------------------

def test_reductions():

    x = np.array([
        [1, 2, 3],
        [4, 5, 6]
    ])

    for axis in [None, 0, 1]:

        assert np.allclose(
            sum_(x, axis=axis),
            np.sum(x, axis=axis)
        )

        assert np.allclose(
            mean(x, axis=axis),
            np.mean(x, axis=axis)
        )

        assert np.allclose(
            min_(x, axis=axis),
            np.min(x, axis=axis)
        )

        assert np.allclose(
            max_(x, axis=axis),
            np.max(x, axis=axis)
        )


def test_reductions_keepdims():

    x = np.array([
        [1, 2, 3],
        [4, 5, 6]
    ])

    assert np.array_equal(
        sum_(x, axis=0, keepdims=True),
        np.sum(x, axis=0, keepdims=True)
    )

    assert np.array_equal(
        sum_(x, axis=1, keepdims=True),
        np.sum(x, axis=1, keepdims=True)
    )


# -------------------------
# Shape operations
# -------------------------

def test_shape_operations():

    x = np.arange(6).reshape(2, 3)

    assert np.array_equal(
        reshape(x, (3, 2)),
        x.reshape(3, 2)
    )

    assert np.array_equal(
        flatten(x),
        x.flatten()
    )

    x = np.ones((1, 3, 1))

    assert np.array_equal(
        squeeze(x),
        np.squeeze(x)
    )

    assert np.array_equal(
        squeeze(x, axis=0),
        np.squeeze(x, axis=0)
    )

    x = np.array([1, 2, 3])

    assert np.array_equal(
        unsqueeze(x, 0),
        np.expand_dims(x, 0)
    )

    assert np.array_equal(
        unsqueeze(x, 1),
        np.expand_dims(x, 1)
    )


# -------------------------
# Mathematical operations
# -------------------------

def test_math():

    x = np.array([1.0, 2.0, 4.0])

    assert np.allclose(exp(x), np.exp(x))
    assert np.allclose(log(x), np.log(x))
    assert np.allclose(sqrt(x), np.sqrt(x))
    assert np.allclose(abs_(-x), np.abs(-x))

    a = np.array([1, 5, 3])
    b = np.array([2, 4, 6])

    assert np.array_equal(
        maximum(a, b),
        np.maximum(a, b)
    )

    assert np.array_equal(
        minimum(a, b),
        np.minimum(a, b)
    )


# -------------------------
# Softmax
# -------------------------

def test_softmax():

    x = np.array([1.0, 2.0, 3.0])

    result = softmax(x)

    assert np.allclose(
        result,
        np.exp(x) / np.sum(np.exp(x))
    )

    assert np.allclose(
        np.sum(result),
        1.0
    )


def test_softmax_large_values():

    x = np.array([1000.0, 1001.0, 1002.0])

    result = softmax(x)

    assert np.all(np.isfinite(result))
    assert np.all(result >= 0)

    assert np.allclose(
        np.sum(result),
        1.0
    )


def test_softmax_axis():

    x = np.array([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0]
    ])

    result = softmax(x, axis=1)

    assert np.allclose(
        np.sum(result, axis=1),
        np.ones(2)
    )

    result = softmax(x, axis=0)

    assert np.allclose(
        np.sum(result, axis=0),
        np.ones(3)
    )