
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

print("Machine Learning")


df = pd.read_csv(
    r"C:\Users\Varalakshmi K\AppData\Local\Temp\Sample - Superstore (2).csv",
    encoding="latin-1"
)


print("\nFirst 5 Rows:")
print(df.head())


print("\nDataset Information:")
df.info()

print("\nDataset Shape:")
print(df.shape)

print("\nStatistical Description:")
print(df.describe())

print("\nColumn Names:")
print(df.columns)

print("\nData Types:")
print(df.dtypes)

print("\nSales Column:")
print(df['Sales'].head())

print("\nMissing Values:")
print(df.isnull().sum())

x = df['Quantity']
y = df['Sales']

print("\nIndependent Variable (X):")
print(x.head())

print("\nDependent Variable (Y):")
print(y.head())

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

print("\nTraining Data:", x_train.shape)
print("Testing Data:", x_test.shape)

model = LinearRegression()

model.fit(x_train.values.reshape(-1, 1), y_train)

print("\nModel trained successfully!")


y_pred = model.predict(x_test.values.reshape(-1, 1))

print("\nPredicted Sales:")
print(y_pred[:10])

print("\nActual Sales:")
print(y_test.head(10))


mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

print("\nModel Coefficient:", model.coef_[0])
print("Model Intercept:", model.intercept_)

plt.scatter(x_test, y_test, color='blue', label='Actual Sales')

plt.scatter(x_test, y_pred, color='red', label='Predicted Sales')

plt.xlabel("Quantity")
plt.ylabel("Sales")
plt.title("Sales Prediction using Simple Linear Regression")

plt.legend()
plt.show()

print("\nSales Prediction Project Completed!")
