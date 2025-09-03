#!/usr/bin/env python3
"""
Simplified Data Download Script for Cryptocurrency Historical Data
"""

import ccxt
import pandas as pd
import os
import time
import logging
from datetime import datetime, timedelta
import json

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def create_data_directories():
    """Create necessary directories"""
    directories = ['data', 'data/raw', 'data/processed', 'data/backup']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)

def initialize_exchange():
    """Initialize the exchange connection"""
    try:
        exchange = ccxt.binance({
            'enableRateLimit': True,
            'timeout': 30000,
        })
        logger.info("Connected to BINANCE exchange")
        return exchange
    except Exception as e:
        logger.error(f"Failed to initialize exchange: {e}")
        raise

def download_symbol_data(exchange, symbol, timeframe, years=4):
    """Download data for a single symbol"""
    logger.info(f"Downloading data for {symbol} ({timeframe})")
    
    try:
        # Calculate date range
        end_date = datetime.now()
        start_date = end_date - timedelta(days=365 * years)
        since = exchange.parse8601(start_date.isoformat() + 'Z')
        until = exchange.parse8601(end_date.isoformat() + 'Z')
        
        # Fetch all OHLCV data
        all_ohlcv = []
        current_since = since
        
        while current_since < until:
            try:
                # Use simple positional arguments
                ohlcv = exchange.fetch_ohlcv(symbol, timeframe, current_since)
                
                if not ohlcv:
                    break
                
                all_ohlcv.extend(ohlcv)
                
                # Update timestamp for next batch
                current_since = ohlcv[-1][0] + 1
                
                # Respect rate limits
                time.sleep(exchange.rateLimit / 1000)
                
            except ccxt.NetworkError as e:
                logger.warning(f"Network error for {symbol}: {e}")
                time.sleep(5)
            except ccxt.ExchangeError as e:
                logger.error(f"Exchange error for {symbol}: {e}")
                break
            except Exception as e:
                logger.error(f"Unexpected error for {symbol}: {e}")
                break
        
        if not all_ohlcv:
            logger.warning(f"No data returned for {symbol}")
            return False
        
        # Convert to DataFrame
        df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df['symbol'] = symbol
        
        # Save to CSV
        clean_symbol = symbol.replace('/', '_')
        filename = f"data/{clean_symbol}_{timeframe}.csv"
        df.to_csv(filename, index=False)
        
        logger.info(f"Successfully downloaded {len(df)} records for {symbol} to {filename}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to download {symbol}: {e}")
        return False

def main():
    """Main function"""
    create_data_directories()
    
    # Configuration
    symbols = [
        "BTC/USDT", "ETH/USDT", "SOL/USDT", "ADA/USDT", 
        "XRP/USDT", "LINK/USDT", "BNB/USDT", "DOT/USDT",
        "AVAX/USDT", "MATIC/USDT"
    ]
    timeframes = ["15m", "1h", "4h"]
    years_of_data = 4
    
    logger.info(f"Downloading data for {len(symbols)} symbols across {len(timeframes)} timeframes")
    
    try:
        exchange = initialize_exchange()
        
        results = {
            'successful': 0,
            'failed': 0,
            'total': len(symbols) * len(timeframes)
        }
        
        # Download data for each symbol and timeframe
        for symbol in symbols:
            for timeframe in timeframes:
                if download_symbol_data(exchange, symbol, timeframe, years_of_data):
                    results['successful'] += 1
                else:
                    results['failed'] += 1
        
        # Generate report
        report = {
            'timestamp': datetime.now().isoformat(),
            'results': results,
            'symbols': symbols,
            'timeframes': timeframes,
            'years_of_data': years_of_data
        }
        
        with open('data/download_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Download completed: {results['successful']} successful, {results['failed']} failed")
        
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())