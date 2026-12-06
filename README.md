# Sales Prediction Using Simple Linear Regression

## Project Overview

This project focuses on predicting product sales using **Simple Linear Regression**, a supervised machine learning algorithm. The project uses the Sample Superstore dataset to analyze the relationship between product Quantity and Sales.

The model is trained using historical sales data and predicts sales based on the quantity of products purchased.

## Objectives

- Understand and analyze the Superstore dataset.
- Perform basic data exploration and inspection.
- Identify independent and dependent variables.
- Build a Simple Linear Regression model.
- Predict sales using product quantity.
- Evaluate model performance using MAE and R² Score.
- Visualize actual and predicted sales values.

## Dataset

**Dataset Name:** Sample Superstore Dataset

The dataset contains 9,994 records and 21 columns, including:

- Order ID
- Order Date
- Ship Date
- Ship Mode
- Customer Name
- Segment
- City
- State
- Region
- Category
- Sub-Category
- Sales
- Quantity
- Discount
- Profit

**Target Variable (Y):** Sales

**Independent Variable (X):** Quantity

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Visual Studio Code

## Machine Learning Algorithm

### Simple Linear Regression

Simple Linear Regression is a supervised machine learning algorithm used to predict a dependent variable based on one independent variable.

In this project:

- X = Quantity
- Y = Sales

The model learns the relationship between quantity and sales from the training data.

## Project Workflow

1. Import required Python libraries.
2. Load the Superstore dataset.
3. Display the first five records.
4. Explore dataset information.
5. Check dataset dimensions.
6. Generate statistical descriptions.
7. Inspect column names and data types.
8. Check for missing values.
9. Select independent and dependent variables.
10. Split the dataset into training and testing sets.
11. Create and train the Linear Regression model.
12. Predict sales using test data.
13. Evaluate model performance.
14. Visualize actual and predicted sales.

## Data Preprocessing

The dataset is inspected using Pandas functions:

- `head()` – Displays the first five records.
- `info()` – Displays dataset information.
- `shape` – Returns the number of rows and columns.
- `describe()` – Generates statistical summaries.
- `isnull().sum()` – Checks missing values.

The dataset is divided into:

- Training Data: 80%
- Testing Data: 20%

## Model Evaluation

The model performance is evaluated using the following metrics:

### Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual and predicted sales values. A lower MAE indicates smaller prediction errors.

### R² Score

R² Score measures how much variation in the target variable is explained by the model. A higher score generally indicates a better fit.

## Visualization

A scatter plot is used to compare actual sales values with predicted sales values.

The visualization helps understand how closely the predictions follow the actual sales data.

## Project Structure

```text
Sales-Prediction-using-Simple-Linear-Regression/
│
├── sales_prediction.py
├── Sample - Superstore.csv
└── README.md
```

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/Sales-Prediction-using-Simple-Linear-Regression.git
```

### 2. Navigate to the Project Folder

```bash
cd Sales-Prediction-using-Simple-Linear-Regression
```

### 3. Install Required Libraries

```bash
pip install pandas numpy matplotlib scikit-learn
```

### 4. Run the Python File

```bash
python sales_prediction.py
```

**Note:** Make sure the Superstore CSV dataset is placed inside the project folder and update the CSV file path in the Python script accordingly.

## Results

The trained Simple Linear Regression model generates sales predictions based on product quantity.

Model performance is evaluated using Mean Absolute Error and R² Score. A visualization is also generated to compare actual and predicted sales values.

## Conclusion

This project demonstrates the implementation of Simple Linear Regression for sales prediction using Python and Scikit-learn.

It provides practical experience in data exploration, preprocessing, model training, prediction, evaluation, and visualization.

## Future Enhancements

- Use multiple independent variables such as Quantity, Discount, and Profit.
- Implement Multiple Linear Regression.
- Improve prediction accuracy through feature engineering.
- Compare different machine learning algorithms.
- Develop an interactive sales prediction dashboard.

## Author

**Varalakshmi K**

B.Sc. Computer Science with Artificial Intelligence

**Project:** Sales Prediction Using Simple Linear Regression
