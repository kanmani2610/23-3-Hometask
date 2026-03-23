# ---------------- IMPORT LIBRARIES ----------------
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ---------------- LOAD DATA ----------------
df = pd.read_csv("Life Expectancy Data.csv")

# ✅ FIX: REMOVE EXTRA SPACES FROM COLUMN NAMES
df.columns = df.columns.str.strip()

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
X = df[['Adult Mortality', 'Alcohol', 'GDP', 'Schooling', 'HIV/AIDS']]
y = df['Life expectancy']

# ---------------- TRAIN-TEST SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- BUILD MODEL ----------------
model = LinearRegression()
model.fit(X_train, y_train)

# ---------------- PREDICTION ----------------
y_pred = model.predict(X_test)

# ---------------- EVALUATION ----------------
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Squared Error (MSE):", mse)
print("R2 Score:", r2)

# ---------------- INTERPRETATION ----------------
coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

print("\nFeature Impact:\n", coefficients)

# ---------------- VISUALIZATION ----------------
plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Life Expectancy")
plt.ylabel("Predicted Life Expectancy")
plt.title("Actual vs Predicted Life Expectancy")
plt.show()
