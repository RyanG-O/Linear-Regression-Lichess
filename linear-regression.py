import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

games_data = pd.read_csv('./games.csv')
games_data.drop(games_data.loc[games_data['rated'] == False].index, inplace=True)

y = games_data['white_rating'].to_numpy()
X = games_data['black_rating'].to_numpy()

# linear model is y_pred = w * X + b
def predict(w, X, b):
    return w * X + b

# mean squared error aka loss function
def mse(y_pred, y):
    return np.mean((y - y_pred) ** 2)


def train(X, y, learning_rate=0.01, epochs=1000):

    loss_over_time = []
    w, b = 1, 0
    n = len(X)

    X_std = np.std(X)
    X_mean = np.mean(X)

    #standardize
    X = (X - X_mean) / X_std

    for epoch in range(epochs):

        y_pred = predict(w, X, b)

        loss_over_time.append(mse(y_pred, y))
        print(mse(y_pred, y))

        dw = (2/n) * np.sum(X * (y_pred - y))
        db = (2/n) * np.sum(y_pred - y)

        w = w - learning_rate * dw
        b = b - learning_rate * db
    
    #unstandardize
    b = b - (w * X_mean) / X_std
    w = w / X_std

    return w, b, loss_over_time

def plot_loss(loss_over_time):
    plt.plot(loss_over_time)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.show()

w, b, loss_over_time = train(X, y)

plot_loss(loss_over_time=loss_over_time)
print('w:', w, '\nb:', b)