import joblib
loaded_model = joblib.load('BMWSalesModel.h5')
predicted_price = loaded_model.predict([[2,2019,0,12473,0,145,52.3,2.0]])
print(f'Predicted price: ${predicted_price[0]:.2f}')

loaded_model = joblib.load('InstaVisitorsMLModel.h5')
predicted_score = loaded_model.predict([[53,42.7]])
print(f'Predicted score: {predicted_score[0]:.2f}')