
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
PS C:\Users\Varalakshmi K\Desktop\Sales-Prediction-using-Simple-Linear-Regression> python sales_prediction.py
Matplotlib is building the font cache; this may take a moment.
Machine Learning

First 5 Rows:
   Row ID        Order ID  Order Date   Ship Date  ...     Sales Quantity Discount    Profit
0       1  CA-2016-152156   11/8/2016  11/11/2016  ...  261.9600        2     0.00   41.9136
1       2  CA-2016-152156   11/8/2016  11/11/2016  ...  731.9400        3     0.00  219.5820
2       3  CA-2016-138688   6/12/2016   6/16/2016  ...   14.6200        2     0.00    6.8714
3       4  US-2015-108966  10/11/2015  10/18/2015  ...  957.5775        5     0.45 -383.0310
4       5  US-2015-108966  10/11/2015  10/18/2015  ...   22.3680        2     0.20    2.5164

[5 rows x 21 columns]

Dataset Information:
<class 'pandas.DataFrame'>
RangeIndex: 9994 entries, 0 to 9993
Data columns (total 21 columns):
 #   Column         Non-Null Count  Dtype  
---  ------         --------------  -----  
 0   Row ID         9994 non-null   int64  
 1   Order ID       9994 non-null   str    
 2   Order Date     9994 non-null   str    
 3   Ship Date      9994 non-null   str    
 4   Ship Mode      9994 non-null   str    
 5   Customer ID    9994 non-null   str    
 6   Customer Name  9994 non-null   str    
 7   Segment        9994 non-null   str    
 8   Country        9994 non-null   str    
 9   City           9994 non-null   str    
 10  State          9994 non-null   str    
 11  Postal Code    9994 non-null   int64  
 12  Region         9994 non-null   str    
 13  Product ID     9994 non-null   str    
 14  Category       9994 non-null   str    
 15  Sub-Category   9994 non-null   str    
 16  Product Name   9994 non-null   str    
 17  Sales          9994 non-null   float64
 18  Quantity       9994 non-null   int64  
 19  Discount       9994 non-null   float64
 20  Profit         9994 non-null   float64
dtypes: float64(3), int64(3), str(15)
memory usage: 3.3 MB

Dataset Shape:
(9994, 21)

Statistical Description:
            Row ID   Postal Code         Sales     Quantity     Discount       Profit
count  9994.000000   9994.000000   9994.000000  9994.000000  9994.000000  9994.000000
mean   4997.500000  55190.379428    229.858001     3.789574     0.156203    28.656896
std    2885.163629  32063.693350    623.245101     2.225110     0.206452   234.260108
min       1.000000   1040.000000      0.444000     1.000000     0.000000 -6599.978000
25%    2499.250000  23223.000000     17.280000     2.000000     0.000000     1.728750
50%    4997.500000  56430.500000     54.490000     3.000000     0.200000     8.666500
75%    7495.750000  90008.000000    209.940000     5.000000     0.200000    29.364000
max    9994.000000  99301.000000  22638.480000    14.000000     0.800000  8399.976000

Column Names:
Index(['Row ID', 'Order ID', 'Order Date', 'Ship Date', 'Ship Mode',
       'Customer ID', 'Customer Name', 'Segment', 'Country', 'City', 'State',
       'Postal Code', 'Region', 'Product ID', 'Category', 'Sub-Category',
       'Product Name', 'Sales', 'Quantity', 'Discount', 'Profit'],
      dtype='str')

Data Types:
Row ID             int64
Order ID             str
Order Date           str
Ship Date            str
Ship Mode            str
Customer ID          str
Customer Name        str
Segment              str
Country              str
City                 str
State                str
Postal Code        int64
Region               str
Product ID           str
Category             str
Sub-Category         str
Product Name         str
Sales            float64
Quantity           int64
Discount         float64
Profit           float64
dtype: object

Sales Column:
0    261.9600
1    731.9400
2     14.6200
3    957.5775
4     22.3680
Name: Sales, dtype: float64

Missing Values:
Row ID           0
Order ID         0
Order Date       0
Ship Date        0
Ship Mode        0
Customer ID      0
Customer Name    0
Segment          0
Country          0
City             0
State            0
Postal Code      0
Region           0
Product ID       0
Category         0
Sub-Category     0
Product Name     0
Sales            0
Quantity         0
Discount         0
Profit           0
dtype: int64

Independent Variable (X):
0    2
1    3
2    2
3    5
4    2
Name: Quantity, dtype: int64

Dependent Variable (Y):
0    261.9600
1    731.9400
2     14.6200
3    957.5775
4     22.3680
Name: Sales, dtype: float64

Training Data: (7995,)
Testing Data: (1999,)

Model trained successfully!

Predicted Sales:
[237.72002251 132.32347789 132.32347789 185.0217502  185.0217502
 237.72002251 185.0217502  132.32347789 132.32347789 606.60792868]

Actual Sales:
3125    563.808
1441     36.672
4510     37.300
39      212.058
4509    171.288
1599     99.136
7363    340.182
9951     17.380
500      22.620
4847     71.632
Name: Sales, dtype: float64

Model Evaluation:
Mean Absolute Error: 274.3677643277054
R2 Score: 0.038655024251615044

Model Coefficient: 52.69827230997423
Model Intercept: 26.926933267192908

Sales Prediction Project Completed!
