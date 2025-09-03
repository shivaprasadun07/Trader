# main.py - Institutional Grade Trading Bot
import os
import asyncio
import logging
import yaml
import pandas as pd
import numpy as np
import ccxt.pro as ccxt
from datetime import datetime, timezone
import sqlite3
import json
from typing import Dict, List, Optional, Tuple
import aiohttp
import psutil
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import warnings
warnings.filterwarnings('ignore')

# Import your existing modules
from model_handler import HybridModel
from risk_manager import RiskManager
from state_manager import StateManager
from telegram_handler import TelegramHandler
from data_handler import DataHandler  # Your enhanced data handler

# --- Setup Logging ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('trading_bot.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("TradingBot")

class InstitutionalTrader:
    def __init__(self, config: Dict):
        self.config = config
        self.exchange = self.connect_exchange()
        self.data_handler = DataHandler()  # Your enhanced data handler
        self.risk_manager = RiskManager(config['risk'])
        self.model = HybridModel(config['model'])
        self.state = StateManager()
        self.telegram = TelegramHandler(config['telegram'])
        
        # Institutional-grade features
        self.is_running = True
        self.circuit_breaker = False
        self.consecutive_errors = 0
        self.max_consecutive_errors = config.get('max_consecutive_errors', 5)
        self.performance_metrics = {
            'trades_today': 0,
            'win_rate': 0.0,
            'avg_profit': 0.0,
            'max_drawdown': 0.0,
            'sharpe_ratio': 0.0
        }
        
        # Market state monitoring
        self.market_volatility = {}
        self.liquidity_conditions = {}
        
        logger.info("Institutional trader initialized")

    def connect_exchange(self):
        """Enhanced exchange connection with better error handling"""
        exchange_config = {
            'apiKey': self.config['exchange']['api_key'],
            'secret': self.config['exchange']['api_secret'],
            'options': {'defaultType': 'future'},
            'enableRateLimit': True,
            'timeout': 30000,
            'rateLimit': 1000,
        }
        
        if self.config['exchange'].get('is_testnet', False):
            exchange_config['options']['sandboxMode'] = True
            
        try:
            exchange = ccxt.binance(exchange_config)
            logger.info(f"Connected to Binance. Testnet: {self.config['exchange'].get('is_testnet', False)}")
            return exchange
        except Exception as e:
            logger.error(f"Failed to connect to exchange: {e}")
            raise

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((ccxt.NetworkError, ccxt.ExchangeError))
    )
    async def safe_exchange_call(self, method, *args, **kwargs):
        """Wrapper for exchange calls with retry logic"""
        return await method(*args, **kwargs)

    async def run(self):
        """Main event loop with enhanced monitoring"""
        logger.info("Starting institutional trading bot...")
        await self.telegram.send_message("🏦 Institutional Trading Bot Started!")
        
        # Create all main tasks
        tasks = [
            asyncio.create_task(self.trade_cycle()),
            asyncio.create_task(self.monitor_open_positions()),
            asyncio.create_task(self.market_analysis_cycle()),
            asyncio.create_task(self.health_check_cycle())
        ]
        
        try:
            await asyncio.gather(*tasks, return_exceptions=True)
        except Exception as e:
            logger.error(f"Critical error in main loop: {e}")
            await self.emergency_shutdown()

    async def trade_cycle(self):
        """Enhanced trading cycle with market regime detection"""
        while self.is_running and not self.circuit_breaker:
            try:
                # Check market conditions before trading
                if not await self.favorable_market_conditions():
                    logger.info("Market conditions not favorable. Skipping trade cycle.")
                    await asyncio.sleep(300)  # Wait 5 minutes
                    continue

                open_positions = len(self.state.get_open_trades())
                if open_positions >= self.config['risk']['max_concurrent_trades']:
                    logger.info(f"Max concurrent trades ({open_positions}) reached. Waiting.")
                    await asyncio.sleep(60)
                    continue

                # Parallelize pair evaluation for speed
                evaluation_tasks = []
                for pair in self.config['strategy']['pairs']:
                    if not self.is_running or self.circuit_breaker:
                        break
                    evaluation_tasks.append(self.evaluate_pair(pair))
                
                await asyncio.gather(*evaluation_tasks)
                
                logger.info("Trade cycle finished. Waiting for next cycle...")
                self.consecutive_errors = 0  # Reset error counter on success
                await asyncio.sleep(60)

            except Exception as e:
                self.consecutive_errors += 1
                logger.error(f"Error in trade cycle ({self.consecutive_errors}/{self.max_consecutive_errors}): {e}")
                
                if self.consecutive_errors >= self.max_consecutive_errors:
                    self.circuit_breaker = True
                    await self.telegram.send_message("🚨 Circuit breaker triggered! Trading halted.")
                    await self.emergency_shutdown()
                
                await asyncio.sleep(60)

    async def evaluate_pair(self, pair: str):
        """Enhanced pair evaluation with ML model integration"""
        try:
            logger.info(f"Evaluating {pair}...")
            
            # 1. Fetch enhanced data (OHLCV + order book features)
            ohlcv = await self.safe_exchange_call(
                self.exchange.fetch_ohlcv, 
                pair, 
                self.config['strategy']['timeframe'], 
                limit=200
            )
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            
            # 2. Get order book features from your data handler
            order_book_features = await self.data_handler.fetch_order_book_features(pair)
            
            # 3. Add technical indicators
            df = self.add_advanced_indicators(df)
            
            # 4. Get prediction from your Hybrid ML model
            features = self.model.process_features(df)
            if features.empty:
                logger.warning(f"Not enough data to generate features for {pair}")
                return
            
            latest_features = features.iloc[-1:]
            prob_long, prob_short = self.model.predict(latest_features)
            
            # 5. Adjust confidence based on market conditions
            adjusted_long_prob = self.adjust_confidence(prob_long, pair, 'long')
            adjusted_short_prob = self.adjust_confidence(prob_short, pair, 'short')
            
            logger.info(f"{pair} -> Long Prob: {adjusted_long_prob:.2f}, Short Prob: {adjusted_short_prob:.2f}")

            # 6. Decision Making with dynamic thresholds
            min_prob = self.dynamic_probability_threshold(pair)
            
            if adjusted_long_prob > min_prob:
                await self.execute_trade(pair, 'long', adjusted_long_prob, latest_features, order_book_features)
            elif adjusted_short_prob > min_prob:
                await self.execute_trade(pair, 'short', adjusted_short_prob, latest_features, order_book_features)

        except Exception as e:
            logger.error(f"Failed to evaluate {pair}: {e}")

    def add_advanced_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add institutional-grade technical indicators"""
        df = df.copy()
        
        # Volatility indicators
        df['atr'] = self.calculate_atr(df, 14)
        df['volatility_ratio'] = self.calculate_volatility_ratio(df, 20)
        
        # Momentum indicators
        df['rsi'] = self.calculate_rsi(df, 14)
        df['macd'], df['macd_signal'] = self.calculate_macd(df, 12, 26, 9)
        
        # Volume indicators
        df['volume_ma'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_ma']
        
        # Price action indicators
        df['price_ma_20'] = df['close'].rolling(window=20).mean()
        df['price_ma_50'] = df['close'].rolling(window=50).mean()
        df['price_ma_200'] = df['close'].rolling(window=200).mean()
        
        return df.dropna()

    def calculate_atr(self, df, period):
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = ranges.max(axis=1)
        return true_range.rolling(period).mean()

    def calculate_rsi(self, df, period):
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    def calculate_macd(self, df, fast, slow, signal):
        exp1 = df['close'].ewm(span=fast, adjust=False).mean()
        exp2 = df['close'].ewm(span=slow, adjust=False).mean()
        macd = exp1 - exp2
        signal_line = macd.ewm(span=signal, adjust=False).mean()
        return macd, signal_line

    def calculate_volatility_ratio(self, df, period):
        returns = df['close'].pct_change()
        return returns.rolling(period).std() * np.sqrt(365)  # Annualized volatility

    def adjust_confidence(self, base_confidence, pair, direction):
        """Adjust model confidence based on market conditions"""
        # Reduce confidence during high volatility
        if pair in self.market_volatility and self.market_volatility[pair] > 0.15:  # 15% volatility threshold
            adjustment = 0.7  # Reduce confidence by 30%
            return base_confidence * adjustment
        
        # Increase confidence during strong trends
        if pair in self.liquidity_conditions and self.liquidity_conditions[pair] > 0.8:  # High liquidity
            adjustment = 1.1  # Increase confidence by 10%
            return min(0.95, base_confidence * adjustment)  # Cap at 95%
        
        return base_confidence

    def dynamic_probability_threshold(self, pair):
        """Adjust probability threshold based on market conditions"""
        base_threshold = self.config['strategy']['min_probability']
        
        # Lower threshold in high volatility (more opportunities)
        if pair in self.market_volatility and self.market_volatility[pair] > 0.2:
            return base_threshold * 0.8  # 20% lower threshold
        
        # Higher threshold in low liquidity (more cautious)
        if pair in self.liquidity_conditions and self.liquidity_conditions[pair] < 0.3:
            return base_threshold * 1.2  # 20% higher threshold
        
        return base_threshold

    async def execute_trade(self, pair: str, side: str, confidence: float, 
                          features: pd.DataFrame, order_book_features: Dict):
        """Enhanced trade execution with institutional risk management"""
        max_retries = 3
        for attempt in range(max_retries):
            try:
                # Get portfolio balance
                balance = await self.safe_exchange_call(self.exchange.fetch_balance)
                portfolio_value = float(balance['total']['USDT'])
                
                # Calculate position size with enhanced risk management
                amount, leverage = self.risk_manager.calculate_position_size(
                    portfolio_value=portfolio_value,
                    confidence=confidence,
                    volatility=features['atr'].iloc[-1] if 'atr' in features else 0.02,
                    liquidity=order_book_features.get('liquidity_concentration', 0.5)
                )
                
                # Set leverage
                await self.safe_exchange_call(self.exchange.set_leverage, leverage, pair)
                
                # Determine order side
                order_side = 'buy' if side == 'long' else 'sell'
                
                logger.info(f"Placing {side} order for {amount} of {pair} at {leverage}x leverage.")
                
                # Create the market order with institutional parameters
                order_params = {
                    'reduceOnly': False,
                    'timeInForce': 'GTC',
                }
                
                order = await self.safe_exchange_call(
                    self.exchange.create_order, 
                    pair, 'market', order_side, amount, order_params
                )
                
                # Calculate dynamic stop loss and take profit
                atr = features['atr'].iloc[-1] if 'atr' in features else 0.02
                entry_price = float(order['price'])
                
                sl_price, tp_price = self.calculate_dynamic_stops(
                    entry_price, side, atr, confidence, 
                    order_book_features.get('volatility', 0.1)
                )
                
                # Record the trade in database
                trade_id = self.state.add_trade(
                    pair=pair,
                    side=side,
                    entry_price=entry_price,
                    amount=float(order['amount']),
                    leverage=leverage,
                    atr=atr,
                    sl_price=sl_price,
                    tp_price=tp_price
                )
                
                # Send detailed trade alert
                await self.telegram.send_trade_alert({
                    'pair': pair,
                    'side': side,
                    'entry_price': entry_price,
                    'size': order['amount'],
                    'leverage': leverage,
                    'confidence': confidence,
                    'sl_price': sl_price,
                    'tp_price': tp_price,
                    'trade_id': trade_id
                })
                
                logger.info(f"✅ Successfully opened {side} trade for {pair}. Trade ID: {trade_id}")
                break  # Success, break out of retry loop
                
            except Exception as e:
                if attempt == max_retries - 1:
                    logger.error(f"Failed to execute trade after {max_retries} attempts: {e}")
                    await self.telegram.send_message(f"❌ Failed to execute trade for {pair} after {max_retries} attempts")
                else:
                    logger.warning(f"Trade attempt {attempt+1} failed, retrying: {e}")
                    await asyncio.sleep(1)

    def calculate_dynamic_stops(self, entry_price, side, atr, confidence, volatility):
        """Calculate dynamic stop loss and take profit levels"""
        # Base ATR multiplier
        base_sl_multiplier = 2.0
        base_tp_multiplier = 3.0
        
        # Adjust based on confidence
        sl_multiplier = base_sl_multiplier * (1.5 - confidence)  # Higher confidence, tighter SL
        tp_multiplier = base_tp_multiplier * confidence  # Higher confidence, higher TP
        
        # Adjust based on volatility
        sl_multiplier *= (1 + volatility)  # Higher volatility, wider SL
        tp_multiplier *= (1 + volatility)  # Higher volatility, wider TP
        
        if side == 'long':
            sl_price = entry_price * (1 - sl_multiplier * atr)
            tp_price = entry_price * (1 + tp_multiplier * atr)
        else:
            sl_price = entry_price * (1 + sl_multiplier * atr)
            tp_price = entry_price * (1 - tp_multiplier * atr)
            
        return sl_price, tp_price

    async def monitor_open_positions(self):
        """Enhanced position monitoring with multiple exit conditions"""
        while self.is_running:
            try:
                open_trades = self.state.get_open_trades()
                if not open_trades:
                    await asyncio.sleep(10)
                    continue

                # Fetch current prices
                tickers = await self.safe_exchange_call(
                    self.exchange.fetch_tickers, 
                    [trade['pair'] for trade in open_trades]
                )
                
                for trade in open_trades:
                    if trade['pair'] in tickers:
                        current_price = tickers[trade['pair']]['last']
                        await self.manage_trade(trade, current_price)

                await asyncio.sleep(15)

            except Exception as e:
                logger.error(f"Error in position monitor: {e}")
                await asyncio.sleep(60)

    async def manage_trade(self, trade: dict, current_price: float):
        """Manage trade with multiple exit strategies"""
        try:
            # Check stop loss
            if self.check_stop_loss(trade, current_price):
                await self.close_trade(trade, current_price, "Stop Loss")
                return
                
            # Check take profit
            if self.check_take_profit(trade, current_price):
                await self.close_trade(trade, current_price, "Take Profit")
                return
                
            # Check trailing stop
            new_sl_price = self.risk_manager.calculate_trailing_sl(trade, current_price)
            if new_sl_price != trade.get('sl_price'):
                self.state.update_sl_price(trade['id'], new_sl_price)
                
            # Check time-based exit (e.g., close after 24 hours)
            if self.check_time_exit(trade):
                await self.close_trade(trade, current_price, "Time Exit")
                return

        except Exception as e:
            logger.error(f"Failed to manage trade {trade['id']}: {e}")

    def check_stop_loss(self, trade, current_price):
        if trade['side'] == 'long':
            return current_price <= trade['sl_price']
        else:
            return current_price >= trade['sl_price']

    def check_take_profit(self, trade, current_price):
        if 'tp_price' not in trade:
            return False
            
        if trade['side'] == 'long':
            return current_price >= trade['tp_price']
        else:
            return current_price <= trade['tp_price']

    def check_time_exit(self, trade):
        # Close trade after 24 hours
        if 'open_timestamp' in trade:
            time_open = time.time() - trade['open_timestamp']
            return time_open > 24 * 60 * 60  # 24 hours
        return False

    async def close_trade(self, trade, current_price, reason):
        """Close trade and record performance"""
        try:
            order_side = 'sell' if trade['side'] == 'long' else 'buy'
            await self.safe_exchange_call(
                self.exchange.create_order, 
                trade['pair'], 'market', order_side, trade['amount'], 
                {'reduceOnly': True}
            )
            
            # Calculate PnL
            if trade['side'] == 'long':
                pnl_pct = ((current_price - trade['entry_price']) / trade['entry_price']) * 100
            else:
                pnl_pct = ((trade['entry_price'] - current_price) / trade['entry_price']) * 100
                
            self.state.close_trade(trade['id'], current_price, pnl_pct)
            
            # Update performance metrics
            self.update_performance_metrics(pnl_pct > 0)
            
            logger.info(f"✅ Position for {trade['pair']} closed. Reason: {reason}. PnL: {pnl_pct:.2f}%")
            await self.telegram.send_message(
                f"💰 TRADE CLOSED\n"
                f"Pair: {trade['pair']}\n"
                f"Reason: {reason}\n"
                f"PnL: {pnl_pct:.2f}%"
            )
            
        except Exception as e:
            logger.error(f"Failed to close trade {trade['id']}: {e}")

    def update_performance_metrics(self, is_win):
        """Update performance tracking metrics"""
        # This would be more sophisticated in production
        self.performance_metrics['trades_today'] += 1
        # Update win rate, etc.

    async def market_analysis_cycle(self):
        """Continuous market analysis for regime detection"""
        while self.is_running:
            try:
                for pair in self.config['strategy']['pairs']:
                    # Analyze market volatility
                    ohlcv = await self.safe_exchange_call(
                        self.exchange.fetch_ohlcv, pair, '1h', limit=24
                    )
                    df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                    returns = df['close'].pct_change().dropna()
                    self.market_volatility[pair] = returns.std() * np.sqrt(365)  # Annualized
                    
                    # Analyze liquidity
                    order_book = await self.safe_exchange_call(
                        self.exchange.fetch_order_book, pair, 50
                    )
                    bid_volume = sum([bid[1] for bid in order_book['bids'][:5]])
                    ask_volume = sum([ask[1] for ask in order_book['asks'][:5]])
                    self.liquidity_conditions[pair] = bid_volume / (bid_volume + ask_volume) if (bid_volume + ask_volume) > 0 else 0.5
                
                await asyncio.sleep(300)  # Analyze every 5 minutes
                
            except Exception as e:
                logger.error(f"Error in market analysis: {e}")
                await asyncio.sleep(60)

    async def favorable_market_conditions(self):
        """Check if market conditions are favorable for trading"""
        # Simple implementation - check if volatility is within acceptable range
        for pair in self.config['strategy']['pairs']:
            if pair in self.market_volatility and self.market_volatility[pair] > 0.25:  # 25% volatility threshold
                return False
        return True

    async def health_check_cycle(self):
        """Continuous health monitoring"""
        while self.is_running:
            try:
                # Check exchange connection
                await self.safe_exchange_call(self.exchange.fetch_time)
                
                # Check database connection
                if not self.state.health_check():
                    logger.warning("Database health check failed")
                
                # Monitor memory usage
                memory_usage = psutil.Process().memory_info().rss / 1024 / 1024
                if memory_usage > 500:  # MB
                    logger.warning(f"High memory usage: {memory_usage:.2f}MB")
                
                # Reset circuit breaker if conditions improve
                if self.circuit_breaker and self.consecutive_errors == 0:
                    self.circuit_breaker = False
                    await self.telegram.send_message("✅ Circuit breaker reset. Trading resumed.")
                
                await asyncio.sleep(300)  # Check every 5 minutes
                
            except Exception as e:
                logger.error(f"Health check failed: {e}")
                await asyncio.sleep(60)

    async def emergency_shutdown(self):
        """Emergency shutdown procedure"""
        logger.error("EMERGENCY SHUTDOWN INITIATED")
        await self.telegram.send_message("🛑 EMERGENCY SHUTDOWN INITIATED")
        
        # Close all open positions
        open_trades = self.state.get_open_trades()
        for trade in open_trades:
            try:
                order_side = 'sell' if trade['side'] == 'long' else 'buy'
                await self.exchange.create_order(
                    trade['pair'], 'market', order_side, trade['amount'], 
                    {'reduceOnly': True}
                )
                logger.info(f"Emergency closed trade {trade['id']}")
            except Exception as e:
                logger.error(f"Failed to emergency close trade {trade['id']}: {e}")
        
        await self.shutdown()

    async def shutdown(self):
        """Graceful shutdown"""
        self.is_running = False
        logger.info("Shutting down bot...")
        
        # Close connections
        if hasattr(self, 'data_handler'):
            await self.data_handler.close()
        if self.exchange:
            await self.exchange.close()
        
        logger.info("Shutdown complete")
        await self.telegram.send_message("🔴 Trading Bot Shutdown Complete")

def validate_config(config: Dict) -> bool:
    """Validate configuration before starting"""
    required_keys = {
        'exchange': ['api_key', 'api_secret'],
        'risk': ['max_concurrent_trades', 'portfolio_pct_per_trade'],
        'strategy': ['pairs', 'timeframe', 'min_probability'],
        'model': ['rf_model_path', 'lstm_weights_path', 'scaler_path', 'feature_names']
    }
    
    for section, keys in required_keys.items():
        if section not in config:
            logger.error(f"Missing section '{section}' in config")
            return False
        for key in keys:
            if key not in config[section]:
                logger.error(f"Missing key '{key}' in section '{section}'")
                return False
                
    return True

async def main():
    """Main application entry point"""
    try:
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        logger.error("FATAL: config.yaml not found. Please create it.")
        return
    except Exception as e:
        logger.error(f"FATAL: Failed to load config: {e}")
        return

    if not validate_config(config):
        logger.error("Invalid configuration. Please check your config.yaml")
        return

    bot = InstitutionalTrader(config)
    try:
        await bot.run()
    except KeyboardInterrupt:
        logger.info("Shutdown signal received.")
    except Exception as e:
        logger.error(f"Fatal error in main: {e}")
    finally:
        await bot.shutdown()

if __name__ == "__main__":
    asyncio.run(main())