import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

df = pd.read_csv('2) Stock Prices Data Set.csv')

df['date'] = pd.to_datetime(df['date'], errors='coerce')

print("Original Dataset:")
print(df.head())

apple_df = df[
    df['symbol'].str.strip().str.upper() == 'AAPL'
].copy()

apple_df = apple_df.sort_values('date')

apple_df = apple_df.dropna(subset=['date', 'close'])

print("\nDuplicate Dates:")
print(apple_df['date'].duplicated().sum())

apple_df = apple_df.drop_duplicates(
    subset='date',
    keep='first'
)

print("\nApple Dataset:")
print(apple_df.head())

print("\nDataset Shape:")
print(apple_df.shape)

plt.figure(figsize=(12, 5))

plt.plot(
    apple_df['date'],
    apple_df['close'],
    label='Closing Price'
)

plt.xlabel('Date')
plt.ylabel('Closing Price')
plt.title('Apple Stock Closing Price Over Time')

plt.legend()
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()

plt.savefig('Stock_Price_Trend.png', dpi=300)

plt.show()

apple_df['MA_30'] = apple_df['close'].rolling(
    window=30
).mean()

print("\nClosing Price and Moving Average:")
print(apple_df[['date', 'close', 'MA_30']].head(35))

plt.figure(figsize=(12, 5))

plt.plot(
    apple_df['date'],
    apple_df['close'],
    label='Daily Closing Price',
    alpha=0.6
)

plt.plot(
    apple_df['date'],
    apple_df['MA_30'],
    label='30-Trading-Day Moving Average'
)

plt.xlabel('Date')
plt.ylabel('Closing Price')

plt.title('Apple Stock Price with 30-Day Moving Average')

plt.legend()
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()

plt.savefig('Stock_Price_Moving_Average.png', dpi=300)

plt.show()

apple_ts = apple_df.set_index('date')['close']

print("\nTime Series Data:")
print(apple_ts.head())

print("\nNumber of Observations:")
print(len(apple_ts))

print("\nMissing Values:")
print(apple_ts.isnull().sum())


period = 252

if len(apple_ts) >= 2 * period:

    decomposition = seasonal_decompose(
        apple_ts,
        model='additive',
        period=period,
        extrapolate_trend='period'
    )

    fig = decomposition.plot()

    fig.set_size_inches(12, 9)

    fig.suptitle(
        'Apple Stock Price Seasonal Decomposition',
        y=1.02
    )

    plt.tight_layout()

    plt.savefig(
        'Stock_Price_Decomposition.png',
        dpi=300,
        bbox_inches='tight'
    )

    plt.show()

    print("\nTrend Component:")
    print(decomposition.trend.head(10))

    print("\nSeasonal Component:")
    print(decomposition.seasonal.head(10))

    print("\nResidual Component:")
    print(decomposition.resid.head(10))

else:

    print("Not enough observations for decomposition.")
