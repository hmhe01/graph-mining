"""
Linear SVM using stochastic gradient descent.
"""
import numpy as np
import sys
import matplotlib.pyplot as plt


def load_data():
    argv = sys.argv[1:]
    for idx, c in enumerate(argv):
        if c == '--train_data':
            train = argv[idx+1]
        elif c == '--train_labels':
            labels = argv[idx+1]
        elif c == '--test_data':
            test = argv[idx+1]
    X_train = np.loadtxt(train, dtype='int', delimiter=",")[:,1:4]
    y_train = np.loadtxt(labels, dtype='int', delimiter=",")[:,1]
    X_test = np.loadtxt(test, dtype='int', delimiter=",")[:,1:4]
    return X_train, [1 if i == 0 else -1 for i in y_train], X_test


def compute_cost(X, y, w, C, b):
    n = X.shape[0]
    d = X.shape[1]
    s = 1/2 * (np.dot(w, w.T))
    r = 0
    for i in range(n):
        p = np.dot(w, X[i]) + b
        r += max(0, 1 - y[i] * p)
    return s + C * r
    # u = sum([max(0, 1 - y[i] * sum([w[j] * X[i][j] for j in range(d)])) for i in range(n)])


def update_criterion(old_cost, new_cost):
    return (100.0 * abs(old_cost - new_cost)) / old_cost


def compute_gradient(X, i, y, w, j, C, b, gradient='w'):
    u = 0
    if gradient == 'w':
        # u = sum([-y[i] * X[i][j] if y[i] * (np.dot(X[i], w) + b) < 1 else 0 for i in range(n)])
        if y[i] * (np.dot(X[i], w) + b) < 1:
                u = -y[i] * X[i][j]
        return w[j] + C * u
    elif gradient == 'b':
        # u = sum([-y[i] if y[i] * (np.dot(X[i], w) + b) < 1 else 0 for i in range(n)])
        if y[i] * (np.dot(X[i], w) + b) < 1:
            u = -y[i]
        return C * u


def sgd(X, y, eta, epsilon, C):
    np.random.seed(666)
    # c = list(zip(X, y))
    # np.random.shuffle(c)
    # X[:], y[:] = zip(*c)
    idx = np.arange(80001)
    np.random.shuffle(idx)

    b = 0
    w = np.zeros(X.shape[1])
    # Compute the initial cost f0
    old_cost = compute_cost(X, y, w, C, b)
    criterion = 0
    k = 1
    w_old = np.array(w)
    first = True
    costs = []
    while (criterion >= epsilon and k < 300) or first == True:
        first = False
        for i in idx:
            for j in range(X.shape[1]):
                dw = compute_gradient(X, i, y, w_old, j, C, b)
                w[j] -= eta * dw
            db = compute_gradient(X, i, y, w, j, C, b, gradient='b')
            b -= eta * db
            w_old = np.array(w)
        new_cost = compute_cost(X, y, w, C, b)
        perc = update_criterion(old_cost, new_cost)
        criterion = 1/2 * (perc + criterion)
        old_cost = new_cost
        print("iteration", k)
        print("cost:", old_cost)
        costs.append(old_cost)
        k += 1
    return w, b, costs

def plot(costs):
    plt.plot(costs)
    plt.ylabel('cost functions')
    plt.xlabel('# of iterations')
    plt.show()


def test(X, y, w, b, validate=False):
    n = X.shape[0]
    y_pred = [1 if np.dot(X[i], w) + b < 0 else 0 for i in range(n)]
    # np.savetxt("sgd_train_labels.csv", y_pred, fmt='%i', delimiter=',')
    i = 80002
    result = []
    while i <= 100000:
        result.append([i, y_pred[i-80002]])
        i += 1
    tp = sum([1 if y_pred[i] == y[i] else 0 for i in range(n)])
    if validate == True:
        np.savetxt("sgd_labels.csv", result, fmt='%i', delimiter=',')


def main():
    X_train, y_train, X_test = load_data()
    eta, epsilon, C = 0.1e-3, 0.003, 100
    w, b, costs = sgd(X_train, y_train, eta, epsilon, C)
    # test(X_test, y_train, w, b, validate=True)
    plot(costs)


if __name__ == '__main__':
    main()
