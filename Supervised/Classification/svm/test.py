from svm import SupportVectorMachine
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
import matplotlib.pyplot as plt



def get_data(n_samples = 200, n_features = 5, test_size = 0.2):

    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_features,
        n_redundant=0,
        n_clusters_per_class=1,
        random_state=42
    )

    X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=42
    )
    return  X_train, X_test, y_train, y_test

    
X_train, X_test, y_train, y_test = get_data(n_samples=300, n_features=2)

y_train = np.where(y_train == 0, -1, 1)
y_test = np.where(y_test == 0, -1, 1)
X_train = (X_train - X_train.mean(axis=0)) / X_train.std(axis=0)
X_test = (X_test - X_test.mean(axis=0)) / X_test.std(axis=0)



C = 30
learning_rate = 0.01
epochs = 1000
svm = SupportVectorMachine(C, epochs, learning_rate)

costs = svm.fit(X_train, y_train)
# plt.plot(costs)
# plt.xlabel("epoch")
# plt.ylabel("cost")
# plt.show()

def plot_svm(model, X, y):
    w = model.W.ravel()   # works for shape (2,) or (1, 2)
    b = model.b

    plt.scatter(X[:, 0], X[:, 1], c=y, cmap="bwr", edgecolors="k")

    # grid covering the data
    x1 = np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 200)
    x2 = np.linspace(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, 200)
    xx, yy = np.meshgrid(x1, x2)
    grid = np.c_[xx.ravel(), yy.ravel()]

    z = (w @ grid.T + b).reshape(xx.shape)

    # margin lines (dashed) and decision boundary (solid)
    plt.contour(xx, yy, z, levels=[-1, 0, 1],
                colors="k", linestyles=["--", "-", "--"])

    # circle points on or inside the margin, or misclassified
    violating = y * (X @ w + b) <= 1
    plt.scatter(X[violating, 0], X[violating, 1],
                s=150, facecolors="none", edgecolors="green")

    plt.title(f"C={model.C}, margin width={2 / np.linalg.norm(w):.2f}")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.show()

plot_svm(svm, X_train, y_train)