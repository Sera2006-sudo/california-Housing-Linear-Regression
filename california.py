
# 1. Import Required Libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


# 2. Load Dataset

housing = fetch_california_housing()

df = pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)

df["Price"] = housing.target


# 3. Select Feature and Target

X = df[["AveRooms"]].values
y = df["Price"].values


# 4. Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# 5. Gradient Descent

# Feature scaling for stable gradient descent
mean = X_train.mean()
std = X_train.std()

X_train_scaled = (X_train - mean) / std
X_test_scaled = (X_test - mean) / std

m = 0.0
c = 0.0

alpha = 0.01
epochs = 1000
n = len(X_train)

for i in range(epochs):

    y_pred = m * X_train_scaled.flatten() + c

    dm = (1/n) * np.sum(
        (y_pred - y_train) * X_train_scaled.flatten()
    )

    dc = (1/n) * np.sum(y_pred - y_train)

    m = m - alpha * dm
    c = c - alpha * dc


# Prediction using Gradient Descent

y_pred_gd = m * X_test_scaled.flatten() + c


# 6. Normal Equation

X_train_bias = np.c_[
    np.ones((len(X_train), 1)),
    X_train
]

X_test_bias = np.c_[
    np.ones((len(X_test), 1)),
    X_test
]

theta = np.linalg.pinv(X_train_bias) @ y_train

y_pred_ne = X_test_bias @ theta


# 7. Evaluation

mse_gd = mean_squared_error(y_test, y_pred_gd)
r2_gd = r2_score(y_test, y_pred_gd)

mse_ne = mean_squared_error(y_test, y_pred_ne)
r2_ne = r2_score(y_test, y_pred_ne)


# 8. Display Results

print("GRADIENT DESCENT RESULTS")

print("MSE:", mse_gd)
print("R2 Score:", r2_gd)

print("\nNORMAL EQUATION RESULTS")

print("MSE:", mse_ne)
print("R2 Score:", r2_ne)


# Display Predicted Prices

print("\nPredicted Prices using Gradient Descent:")
print(y_pred_gd[:10])

print("\nPredicted Prices using Normal Equation:")
print(y_pred_ne[:10])


# 9. Visualization

plt.figure(figsize=(10, 6))

plt.scatter(X_test, y_test, color="blue",
            label="Actual Prices", alpha=0.5)

# Sort values for plotting regression lines
sorted_indices = np.argsort(X_test.flatten())

plt.plot(
    X_test.flatten()[sorted_indices],
    y_pred_gd[sorted_indices],
    color="red",
    label="Gradient Descent"
)

plt.plot(
    X_test.flatten()[sorted_indices],
    y_pred_ne[sorted_indices],
    color="green",
    linestyle="--",
    label="Normal Equation"
)

plt.xlabel("Average Rooms (AveRooms)")
plt.ylabel("House Price")
plt.title("Linear Regression - California Housing Dataset")

plt.legend()
plt.show()
