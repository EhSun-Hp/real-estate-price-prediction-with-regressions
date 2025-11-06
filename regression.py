import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# Example dataset
data = pd.DataFrame({
    'area': [1200, 1500, 800, 2000, 1800],
    'bedrooms': [3, 4, 2, 5, 4],
    'bathrooms': [2, 3, 1, 4, 3],
    'price': [240000, 310000, 170000, 450000, 370000]
})

# Features (X) and target (y)
X = data[['area', 'bedrooms', 'bathrooms']]
y = data['price']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("R² Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)
