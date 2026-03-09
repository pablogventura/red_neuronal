"""
Entrenamiento de la CNN con MNIST. Solo NumPy; sin frameworks de ML.
"""
import numpy as np
from mnist_loader import load_mnist
from cnn import CNN

def main():
    print("Cargando MNIST...")
    X_train, y_train, X_test, y_test = load_mnist()
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    model = CNN(seed=42)
    lr = 0.01
    batch_size = 64
    epochs = 3
    n_train = X_train.shape[0]
    n_batches = n_train // batch_size

    for epoch in range(epochs):
        perm = np.random.permutation(n_train)
        epoch_loss = 0.0
        for b in range(n_batches):
            idx = perm[b * batch_size : (b + 1) * batch_size]
            x_batch = X_train[idx]
            y_batch = y_train[idx]

            loss, _ = model.forward(x_batch, y_batch)
            model.backward()
            model.update(lr)
            epoch_loss += loss

        epoch_loss /= n_batches
        # Evaluación rápida en subset de test
        n_eval = 1000
        preds = model.predict(X_test[:n_eval])
        acc = np.mean(preds == y_test[:n_eval])
        print(f"Epoch {epoch + 1}/{epochs}  loss={epoch_loss:.4f}  test_acc(1k)={acc:.4f}")

    # Evaluación final en todo el test
    print("\nEvaluando en todo el test set...")
    test_preds = []
    eval_batch = 256
    for start in range(0, X_test.shape[0], eval_batch):
        end = min(start + eval_batch, X_test.shape[0])
        test_preds.append(model.predict(X_test[start:end]))
    test_preds = np.concatenate(test_preds)
    final_acc = np.mean(test_preds == y_test)
    print(f"Precisión final en test: {final_acc:.4f} ({final_acc*100:.2f}%)")

if __name__ == "__main__":
    main()
