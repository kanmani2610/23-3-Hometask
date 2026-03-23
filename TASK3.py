# ---------------- IMPORT LIBRARIES ----------------
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import PolynomialFeatures

# ---------------- LOAD DATA ----------------
df = pd.read_csv("auto-mpg.csv")   # change filename if needed

# ---------------- EXPLORE DATA ----------------
print("First 5 rows:\n", df.head())

print("\nDataset Info:\n")
print(df.info())

print("\nStatistical Summary:\n", df.describe())

# Check missing values
print("\nMissing Values:\n", df.isnull().sum())

# ---------------- HANDLE MISSING VALUES ----------------
df = df.fillna(df.mean(numeric_only=True))

# ---------------- SELECT FEATURES & TARGET ----------------
X = df[['displacement', 'horsepower', 'weight', 'acceleration']]
y = df['mpg']

# ---------------- TRAIN-TEST SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- POLYNOMIAL TRANSFORMATION ----------------
poly = PolynomialFeatures(degree=2)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# ---------------- BUILD MODEL ----------------
model = LinearRegression()
model.fit(X_train_poly, y_train)

# ---------------- PREDICTION ----------------
y_pred = model.predict(X_test_poly)

# ---------------- EVALUATION ----------------
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Squared Error (MSE):", mse)
print("R2 Score:", r2)

# ---------------- INTERPRETATION ----------------
print("\nNumber of Features after Polynomial Expansion:", X_train_poly.shape[1])

# ---------------- VISUALIZATION ----------------
plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual MPG")
plt.ylabel("Predicted MPG")
plt.title("Actual vs Predicted MPG (Polynomial Regression)")
plt.show()