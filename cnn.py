"""
CNN desde cero: solo NumPy. Sin frameworks de ML.
Cálculo explícito de forward y backprop para cada capa.
Las convoluciones usan la misma fórmula (correlación 2D) vectorizada con NumPy.
"""
import numpy as np


class Conv2D:
    """
    Capa convolucional 2D. Forward: correlación 2D (suma de ventana * kernel) + bias.
    Backward: gradientes por la misma regla de la cadena.
    Todo con operaciones NumPy puras (sin bucles sobre píxeles).
    """

    def __init__(self, in_channels, out_channels, kernel_size, seed=42):
        self.in_c = in_channels
        self.out_c = out_channels
        self.kH = self.kW = kernel_size
        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size + out_channels))
        self.W = rng.standard_normal((out_channels, in_channels, self.kH, self.kW)).astype(np.float32) * scale
        self.b = np.zeros((out_channels,), dtype=np.float32)
        self.cache = None

    def forward(self, x):
        # x: (N, C_in, H, W)
        N, C, H, W = x.shape
        Hout = H - self.kH + 1
        Wout = W - self.kW + 1
        # Ventanas 2D por canal (vista sin copia)
        from numpy.lib.stride_tricks import as_strided
        sN, sC, sH, sW = x.strides
        patches = as_strided(
            x,
            shape=(N, C, Hout, Wout, self.kH, self.kW),
            strides=(sN, sC, sH, sW, sH, sW),
            writeable=False,
        )
        # Correlación: suma sobre (C_in, kH, kW); salida (N, C_out, H', W')
        out = np.einsum("nchwij,ocij->nohw", patches, self.W)
        out = out + self.b[:, None, None]
        self.cache = (x,)
        return out

    def backward(self, dout):
        # dout: (N, out_c, Hout, Wout)
        x, = self.cache
        N, C, H, W = x.shape
        Hout, Wout = dout.shape[2], dout.shape[3]
        from numpy.lib.stride_tricks import as_strided
        sN, sC, sH, sW = x.strides
        patches = as_strided(
            x,
            shape=(N, C, Hout, Wout, self.kH, self.kW),
            strides=(sN, sC, sH, sW, sH, sW),
            writeable=False,
        )
        self.db = np.sum(dout, axis=(0, 2, 3))
        # dW: por cada (co, ci, i, j) suma sobre n,h,w: patches[n,ci,h,w,i,j] * dout[n,co,h,w]
        self.dW = np.einsum("nchwij,nohw->ocij", patches, dout)
        # dx: gradiente respecto a x = correlación de dout con kernel rotado 180°
        k_rot = np.rot90(self.W, 2, axes=(2, 3))  # (C_out, C_in, kH, kW)
        dx = np.zeros_like(x)
        for i in range(self.kH):
            for j in range(self.kW):
                dx[:, :, i : i + Hout, j : j + Wout] += np.einsum(
                    "nohw,oc->nchw", dout, k_rot[:, :, i, j]
                )
        return dx


def relu_forward(x):
    return np.maximum(0, x)


def relu_backward(x, dout):
    return dout * (x > 0).astype(np.float32)


class MaxPool2D:
    """Max pooling 2x2 con stride 2."""

    def __init__(self, size=2, stride=2):
        self.size = size
        self.stride = stride
        self.cache = None

    def forward(self, x):
        # x: (N, C, H, W)
        N, C, H, W = x.shape
        Hout = (H - self.size) // self.stride + 1
        Wout = (W - self.size) // self.stride + 1
        out = np.zeros((N, C, Hout, Wout), dtype=np.float32)
        max_idx = np.zeros((N, C, Hout, Wout, 2), dtype=np.int32)  # pos (i,j) del máximo
        for n in range(N):
            for c in range(C):
                for i in range(Hout):
                    for j in range(Wout):
                        si, sj = i * self.stride, j * self.stride
                        block = x[n, c, si : si + self.size, sj : sj + self.size]
                        out[n, c, i, j] = np.max(block)
                        mi, mj = np.unravel_index(np.argmax(block), block.shape)
                        max_idx[n, c, i, j] = (si + mi, sj + mj)
        self.cache = (x.shape, max_idx)
        return out

    def backward(self, dout):
        shape, max_idx = self.cache
        dx = np.zeros(shape, dtype=np.float32)
        N, C, Hout, Wout = dout.shape
        for n in range(N):
            for c in range(C):
                for i in range(Hout):
                    for j in range(Wout):
                        mi, mj = max_idx[n, c, i, j]
                        dx[n, c, mi, mj] += dout[n, c, i, j]
        return dx


def flatten_forward(x):
    # (N, C, H, W) -> (N, C*H*W)
    return x.reshape(x.shape[0], -1)


def flatten_backward(x_shape, dout):
    return dout.reshape(x_shape)


class Dense:
    """Capa fully connected: y = x @ W.T + b"""

    def __init__(self, in_features, out_features, seed=42):
        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / (in_features + out_features))
        self.W = rng.standard_normal((out_features, in_features)).astype(np.float32) * scale
        self.b = np.zeros((out_features,), dtype=np.float32)
        self.cache = None

    def forward(self, x):
        # x: (N, in_f)
        self.cache = (x,)
        return x @ self.W.T + self.b

    def backward(self, dout):
        x, = self.cache
        self.dW = dout.T @ x
        self.db = np.sum(dout, axis=0)
        return dout @ self.W


def softmax_cross_entropy_forward(logits, y_true):
    """
    Softmax + Cross-Entropy estable (resta del máximo).
    logits: (N, K), y_true: (N,) índices de clase.
    Devuelve pérdida escalar y probabilidades (N, K) para backward.
    """
    N, K = logits.shape
    logits_stable = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(logits_stable)
    probs = exp / np.sum(exp, axis=1, keepdims=True)
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(N), y_true] = 1.0
    loss = -np.sum(one_hot * np.log(probs + 1e-12)) / N
    return loss, probs, one_hot


def softmax_cross_entropy_backward(probs, one_hot, N):
    """Gradiente de CE respecto a logits: (p - y) / N"""
    return (probs - one_hot) / N


class CNN:
    """
    CNN pequeña para MNIST.
    Arquitectura: Conv(1->32,5x5) -> ReLU -> MaxPool -> Conv(32->64,5x5) -> ReLU -> MaxPool -> Flatten -> Dense(1024->256) -> ReLU -> Dense(256->10)
    """

    def __init__(self, seed=42):
        self.conv1 = Conv2D(1, 32, 5, seed=seed)
        self.pool1 = MaxPool2D(2, 2)
        self.conv2 = Conv2D(32, 64, 5, seed=seed + 1)
        self.pool2 = MaxPool2D(2, 2)
        # Tras conv1: 28-5+1=24, pool -> 12. Conv2: 12-5+1=8, pool -> 4. 4*4*64=1024
        self.fc1 = Dense(1024, 256, seed=seed + 2)
        self.fc2 = Dense(256, 10, seed=seed + 3)
        self._cache = {}

    def forward(self, x, y_true=None):
        # x: (N, 28, 28) -> añadir canal (N, 1, 28, 28)
        if x.ndim == 3:
            x = x[:, np.newaxis, :, :]
        h = self.conv1.forward(x)
        h = relu_forward(h)
        self._cache["relu1"] = h.copy()
        h = self.pool1.forward(h)
        self._cache["pool1_shape"] = h.shape

        h = self.conv2.forward(h)
        h = relu_forward(h)
        self._cache["relu2"] = h.copy()
        h = self.pool2.forward(h)
        self._cache["pool2_shape"] = h.shape
        self._cache["flatten_shape"] = x.shape

        h = flatten_forward(h)
        h = self.fc1.forward(h)
        h = relu_forward(h)
        self._cache["relu3"] = h.copy()
        logits = self.fc2.forward(h)

        if y_true is not None:
            loss, probs, one_hot = softmax_cross_entropy_forward(logits, y_true)
            self._cache["ce"] = (probs, one_hot, x.shape[0])
            return loss, probs
        return logits

    def backward(self):
        probs, one_hot, N = self._cache["ce"]
        d = softmax_cross_entropy_backward(probs, one_hot, N)
        d = self.fc2.backward(d)
        d = relu_backward(self._cache["relu3"], d)
        d = self.fc1.backward(d)
        d = flatten_backward(self._cache["pool2_shape"], d)
        d = self.pool2.backward(d)
        d = relu_backward(self._cache["relu2"], d)
        d = self.conv2.backward(d)
        d = self.pool1.backward(d)
        d = relu_backward(self._cache["relu1"], d)
        self.conv1.backward(d)

    def update(self, lr):
        self.conv1.W -= lr * self.conv1.dW
        self.conv1.b -= lr * self.conv1.db
        self.conv2.W -= lr * self.conv2.dW
        self.conv2.b -= lr * self.conv2.db
        self.fc1.W -= lr * self.fc1.dW
        self.fc1.b -= lr * self.fc1.db
        self.fc2.W -= lr * self.fc2.dW
        self.fc2.b -= lr * self.fc2.db

    def predict(self, x):
        logits = self.forward(x)
        if logits.ndim == 2:
            return np.argmax(logits, axis=1)
        return np.argmax(logits, axis=1)
