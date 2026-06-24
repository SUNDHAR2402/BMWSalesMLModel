import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score
import joblib

df=pd.read_excel(r'D:\MLDatasets\BMWSales.xlsx')
# print(df.head())
# print(df.info())
# print(df.describe())
le=LabelEncoder()
df['fuelType']=le.fit_transform(df['fuelType'])
df['transmission']=le.fit_transform(df['transmission'])
df['model']=le.fit_transform(df['model'])
x=df[['model','year','transmission','mileage','fuelType','tax','mpg','engineSize']]
y=df['price']

X_train, X_test, y_train, y_test =train_test_split(x,y,test_size=0.2)
model = RandomForestRegressor()
model.fit(X_train, y_train)

y_pred= model.predict(X_test)
print(X_test)
print(y_pred)

r2 = r2_score(y_test, y_pred)
print("Random Forest R2:", r2)

X = df.drop('price', axis=1)
corr = df.corr()
plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True)
plt.show()

plt.scatter(range(len(y_test)), y_test, label="Actual Price", color='blue')
plt.scatter(range(len(y_pred)), y_pred, label="Predicted Price", color='red')
plt.xlabel("Index")
plt.ylabel("Price")
plt.title("Actual vs Predicted Comparison")
plt.legend()
plt.show()

plt.scatter(range(20), y_test[:20], label="Actual", color='blue')
plt.scatter(range(20), y_pred[:20], label="Predicted", color='red')
plt.xlabel("Index")
plt.ylabel("Price")
plt.title("Actual vs Predicted (20 Data Points)")
plt.legend()
plt.show()

joblib.dump(model, 'BMWSalesModel.h5')
