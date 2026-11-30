import os
import time
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# Load Diamonds dataset (path relative to this script, so it runs from any directory)
data = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "diamonds.csv"))

# Ordinal-encode the graded categories, worst -> best
grades = {
    "cut": ["Fair", "Good", "Very Good", "Premium", "Ideal"],
    "color": ["J", "I", "H", "G", "F", "E", "D"],
    "clarity": ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"],
}
for col, order in grades.items():
    data[col] = data[col].map({g: i for i, g in enumerate(order)})

# Split the dataset into features and target variable
features = ["carat", "cut", "color", "clarity", "depth", "table", "x", "y", "z"]
X = data[features]
y = data["price"]

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a RandomForestRegressor model on all vCPUs
start_train_time = time.time()
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
end_train_time = time.time()

# Make predictions
start_pred_time = time.time()
predictions = model.predict(X_test)
end_pred_time = time.time()

# Calculate MSE
mse = mean_squared_error(y_test, predictions)

# Log timing metrics
print("vCPUs: {}".format(os.cpu_count()))
print("Training Time: {:.2f} seconds".format(end_train_time - start_train_time))
print("Inference Time: {:.2f} seconds".format(end_pred_time - start_pred_time))
print("Mean Squared Error: {:.2f}".format(mse))
