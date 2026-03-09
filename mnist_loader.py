"""
Cargador de MNIST en formato IDX (binario).
Sin dependencias de frameworks de ML; solo stdlib + numpy.
"""
import gzip
import struct
import os
from urllib.request import urlretrieve

import numpy as np

BASE_URL = "https://datasets.mlpack.org/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _read_idx_images(path: str) -> np.ndarray:
    """Lee archivo IDX de imágenes (idx3-ubyte)."""
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return data.reshape(n, rows, cols).astype(np.float32) / 255.0


def _read_idx_labels(path: str) -> np.ndarray:
    """Lee archivo IDX de etiquetas (idx1-ubyte)."""
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049
        return np.frombuffer(f.read(), dtype=np.uint8)


def download_mnist(data_dir: str = "data") -> None:
    """Descarga los archivos MNIST si no existen."""
    os.makedirs(data_dir, exist_ok=True)
    for name, filename in FILES.items():
        path = os.path.join(data_dir, filename)
        if not os.path.exists(path):
            urlretrieve(BASE_URL + filename, path)
            print(f"Descargado: {filename}")


def load_mnist(data_dir: str = "data"):
    """
    Carga MNIST. Descarga automáticamente si hace falta.
    Devuelve: (X_train, y_train, X_test, y_test)
    - X: (N, 28, 28) float32 en [0, 1]
    - y: (N,) uint8 etiquetas 0-9
    """
    download_mnist(data_dir)
    X_train = _read_idx_images(os.path.join(data_dir, FILES["train_images"]))
    y_train = _read_idx_labels(os.path.join(data_dir, FILES["train_labels"]))
    X_test = _read_idx_images(os.path.join(data_dir, FILES["test_images"]))
    y_test = _read_idx_labels(os.path.join(data_dir, FILES["test_labels"]))
    return X_train, y_train, X_test, y_test
