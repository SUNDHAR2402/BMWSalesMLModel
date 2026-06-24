# BMW Sales Price Prediction using Machine Learning

## Project Overview
This project predicts the selling price of BMW cars using Machine Learning. The model is trained on BMW sales data and uses various vehicle features such as model, year, mileage, fuel type, transmission, tax, MPG, and engine size to estimate the car price.

## Features
- Data preprocessing using Label Encoding
- Feature selection and preparation
- Random Forest Regression model
- Price prediction for BMW vehicles
- Model performance evaluation using R² Score
- Correlation Heatmap Visualization
- Actual vs Predicted Price Comparison Graphs
- Model saving using Joblib

## Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-Learn
- Joblib

## Dataset Features
| Feature | Description |
|----------|-------------|
| model | BMW Car Model |
| year | Manufacturing Year |
| transmission | Transmission Type |
| mileage | Distance Travelled |
| fuelType | Fuel Type |
| tax | Road Tax |
| mpg | Miles Per Gallon |
| engineSize | Engine Capacity |
| price | Target Variable |

## Machine Learning Workflow
1. Load BMW sales dataset
2. Encode categorical features
3. Split dataset into training and testing sets
4. Train Random Forest Regressor
5. Predict vehicle prices
6. Evaluate model performance
7. Visualize results
8. Save trained model

## Model Used
**Random Forest Regressor**

Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve prediction accuracy and reduce overfitting.

## Performance Metric
- R² Score (Coefficient of Determination)

## Visualizations
- Correlation Heatmap
- Actual vs Predicted Price Scatter Plot
- Sample Prediction Comparison Plot

## Project Structure
