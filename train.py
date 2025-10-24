import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib
df = pd.read_csv('Housing.csv')

print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())
model_features = ['area', 'bedrooms', 'bathrooms', 'stories',
                  'mainroad', 'guestroom', 'basement',
                  'hotwaterheating', 'airconditioning', 'prefarea']

df1 = pd.get_dummies(df, columns=['mainroad', 'guestroom', 'basement', 'hotwaterheating',
                                  'airconditioning', 'prefarea'], drop_first=True)
x = df1[['area', 'bedrooms', 'bathrooms', 'stories',
        'mainroad_yes', 'guestroom_yes', 'basement_yes',
         'hotwaterheating_yes', 'airconditioning_yes', 'prefarea_yes']]
y = df1['price']
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(x_train, y_train)

joblib.dump(model, 'model.pkl')
joblib.dump(model_features, 'model_features.pkl')

y_pred = model.predict(x_test)
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R^2 Score:", r2_score(y_test, y_pred))

new_house = [[4000, 4, 3, 2, 1, 0, 1, 0, 1, 1]]
pred = model.predict(new_house)
print("Predicted price for the new house:", pred[0])

