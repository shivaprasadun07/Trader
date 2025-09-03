import ccxt
from datetime import datetime, timedelta

# Test basic CCXT functionality
print("Testing CCXT version:", ccxt.__version__)

exchange = ccxt.binance()
symbol = "BTC/USDT"
timeframe = "15m"
since = exchange.parse8601((datetime.now() - timedelta(days=7)).isoformat() + 'Z')

print("Testing fetch_ohlcv with positional arguments...")
try:
    # Test with positional arguments (compatible with older versions)
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since)
    print(f"Success! Downloaded {len(ohlcv)} records")
    print("First record:", ohlcv[0] if ohlcv else "No data")
except Exception as e:
    print(f"Error with positional args: {e}")

print("\nTesting fetch_ohlcv with named arguments...")
try:
    # Test with named arguments (might not work in older versions)
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since)
    print(f"Success! Downloaded {len(ohlcv)} records")
    print("First record:", ohlcv[0] if ohlcv else "No data")
except Exception as e:
    print(f"Error with named args: {e}")
