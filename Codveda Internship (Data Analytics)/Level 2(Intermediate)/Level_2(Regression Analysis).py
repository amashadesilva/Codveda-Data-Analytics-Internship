import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

df = pd.read_csv('2) Stock Prices Data Set.csv')

print("Original Dataset:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

df['date'] = pd.to_datetime(df['date'], errors='coerce')

apple_df = df[df['symbol'].str.strip().str.upper() == 'AAPL'].copy()

apple_df = apple_df.sort_values('date')

required_columns = [
    'date', 'open', 'high', 'low', 'volume', 'close'
]

apple_df = apple_df.dropna(subset=required_columns)

print("\nApple Dataset:")
print(apple_df.head())

print("\nApple Dataset Shape:")
print(apple_df.shape)

X = apple_df[['open', 'high', 'low', 'volume']]

y = apple_df['close']

split_index = int(len(apple_df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

comparison = pd.DataFrame({
    'Date': apple_df['date'].iloc[split_index:].values,
    'Actual Price': y_test.values,
    'Predicted Price': y_pred
})

print("\nActual vs Predicted Prices:")
print(comparison.head(10))

r2 = r2_score(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

mae = mean_absolute_error(y_test, y_pred)

print("\nModel Evaluation:")

print("R-squared:", r2)
print("Mean Squared Error:", mse)
print("Mean Absolute Error:", mae)

print("\nIntercept:")
print(model.intercept_)

coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
})

print("\nRegression Coefficients:")
print(coefficients)

plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--',
    label='Perfect Prediction'
)

plt.xlabel('Actual Closing Price')
plt.ylabel('Predicted Closing Price')
plt.title('Actual vs Predicted Stock Prices')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig('Regression_Actual_vs_Predicted.png', dpi=300)

plt.show()

plt.figure(figsize=(12, 5))

plt.plot(
    comparison['Date'],
    comparison['Actual Price'],
    label='Actual Price'
)

plt.plot(
    comparison['Date'],
    comparison['Predicted Price'],
    label='Predicted Price'
)

plt.xlabel('Date')
plt.ylabel('Closing Price')
plt.title('Actual vs Predicted Stock Prices Over Time')
plt.legend()
plt.xticks(rotation=45)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig('Regression_Predictions_Over_Time.png', dpi=300)

plt.show()

print("\nRegression Analysis Completed!")
