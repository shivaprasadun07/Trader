# data_handler.py (Enhanced Production Version)
import ccxt
import numpy as np
import pandas as pd
import time
import logging
import asyncio
import aiohttp
import websockets
import threading
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import pyarrow as pa
import pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
import warnings
import os
from enum import Enum
import signal
import uuid
from threading import Lock, RLock
from contextlib import contextmanager
import aiosqlite
from collections import deque
warnings.filterwarnings('ignore')

# ------------------------
# Setup logging with rotation
# ------------------------
from logging.handlers import RotatingFileHandler

log_formatter = logging.Formatter(
    '%(asctime)s.%(msecs)03d UTC [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# File handler with rotation (10MB max, 5 backup files)
file_handler = RotatingFileHandler(
    'orderbook_data.log', 
    maxBytes=10*1024*1024, 
    backupCount=5
)
file_handler.setFormatter(log_formatter)

# Stream handler
stream_handler = logging.StreamHandler()
stream_handler.setFormatter(log_formatter)

# Setup root logger
logging.basicConfig(
    level=logging.INFO,
    handlers=[file_handler, stream_handler]
)
logger = logging.getLogger(__name__)

# ------------------------
# Configuration with Environment Variables
# ------------------------
class Config:
    MAX_RETRIES = int(os.getenv('MAX_RETRIES', '5'))
    INITIAL_RETRY_DELAY = float(os.getenv('INITIAL_RETRY_DELAY', '1.0'))
    ORDER_BOOK_DEPTH = int(os.getenv('ORDER_BOOK_DEPTH', '100'))
    TOP_N_LEVELS = int(os.getenv('TOP_N_LEVELS', '20'))
    SYMBOLS = os.getenv('SYMBOLS', 'BTC/USDT,ETH/USDT,BNB/USDT,SOL/USDT,XRP/USDT').split(',')
    VOLATILITY_WINDOW = int(os.getenv('VOLATILITY_WINDOW', '20'))
    UPDATE_INTERVAL = float(os.getenv('UPDATE_INTERVAL', '1.0'))
    PERSIST_INTERVAL = float(os.getenv('PERSIST_INTERVAL', '60.0'))
    NORMALIZATION_WINDOW = int(os.getenv('NORMALIZATION_WINDOW', '100'))
    MAX_WORKERS = int(os.getenv('MAX_WORKERS', '10'))
    DB_PATH = os.getenv('DB_PATH', 'orderbook_data.db')
    PARQUET_PATH = os.getenv('PARQUET_PATH', 'orderbook_data/')
    WEBSOCKET_ENABLED = os.getenv('WEBSOCKET_ENABLED', 'True').lower() == 'true'
    WEBSOCKET_DEPTH = int(os.getenv('WEBSOCKET_DEPTH', '20'))
    ADAPTIVE_THRESHOLD_FACTOR = float(os.getenv('ADAPTIVE_THRESHOLD_FACTOR', '1.5'))
    MAX_BUFFER_SIZE = int(os.getenv('MAX_BUFFER_SIZE', '10000'))
    HEALTH_CHECK_INTERVAL = float(os.getenv('HEALTH_CHECK_INTERVAL', '30.0'))
    WEBSOCKET_RECONNECT_DELAY = float(os.getenv('WEBSOCKET_RECONNECT_DELAY', '5.0'))
    MAX_WEBSOCKET_RECONNECT_ATTEMPTS = int(os.getenv('MAX_WEBSOCKET_RECONNECT_ATTEMPTS', '10'))
    DB_BATCH_SIZE = int(os.getenv('DB_BATCH_SIZE', '1000'))
    HISTORICAL_DATA_RETENTION_DAYS = int(os.getenv('HISTORICAL_DATA_RETENTION_DAYS', '7'))

class DataSource(Enum):
    REST = "rest"
    WEBSOCKET = "websocket"

# ------------------------
# Data Structures
# ------------------------
@dataclass
class OrderBookFeatures:
    symbol: str
    timestamp: datetime
    spread: float
    spread_ratio: float
    imbalance: float
    mid_price: float
    weighted_mid_price: float
    order_book_depth: float
    volatility: float
    bid_volume: float
    ask_volume: float
    vwap_bid: float
    vwap_ask: float
    slope_ratio: float
    liquidity_concentration: float
    imbalance_volatility: float
    normalized_imbalance: float
    data_source: str
    latency_ms: float
    
    def to_dict(self):
        return asdict(self)
    
    def to_json(self):
        return json.dumps(self.to_dict(), default=str)

# ------------------------
# Thread-safe data structures
# ------------------------
class ThreadSafeDict:
    def __init__(self):
        self._data = {}
        self._lock = RLock()
    
    def __getitem__(self, key):
        with self._lock:
            return self._data[key]
    
    def __setitem__(self, key, value):
        with self._lock:
            self._data[key] = value
    
    def get(self, key, default=None):
        with self._lock:
            return self._data.get(key, default)
    
    def pop(self, key, default=None):
        with self._lock:
            return self._data.pop(key, default)
    
    def keys(self):
        with self._lock:
            return list(self._data.keys())
    
    def values(self):
        with self._lock:
            return list(self._data.values())
    
    def items(self):
        with self._lock:
            return list(self._data.items())
    
    def clear(self):
        with self._lock:
            self._data.clear()

class ThreadSafeDeque:
    def __init__(self, maxlen=None):
        self._deque = deque(maxlen=maxlen)
        self._lock = RLock()
    
    def append(self, item):
        with self._lock:
            self._deque.append(item)
    
    def appendleft(self, item):
        with self._lock:
            self._deque.appendleft(item)
    
    def pop(self):
        with self._lock:
            return self._deque.pop()
    
    def popleft(self):
        with self._lock:
            return self._deque.popleft()
    
    def clear(self):
        with self._lock:
            self._deque.clear()
    
    def __len__(self):
        with self._lock:
            return len(self._deque)
    
    def __getitem__(self, index):
        with self._lock:
            return self._deque[index]

# ------------------------
# Enhanced Binance Client with WebSocket
# ------------------------
class BinanceOrderBookClient:
    def __init__(self):
        self.exchange = ccxt.binance({
            'enableRateLimit': True,
            'options': {'defaultType': 'spot', 'adjustForTimeDifference': True}
        })
        self.session = None
        self.executor = ThreadPoolExecutor(max_workers=Config.MAX_WORKERS)
        self.websocket_connections = ThreadSafeDict()
        self.websocket_data = ThreadSafeDict()
        self.websocket_reconnect_attempts = ThreadSafeDict()
        self.websocket_tasks = ThreadSafeDict()
        
    async def fetch_order_book_async(self, symbol: str, limit: int = Config.ORDER_BOOK_DEPTH) -> Dict:
        """Async REST API fetch with proper error handling"""
        if self.session is None:
            self.session = aiohttp.ClientSession()
        
        symbol_clean = symbol.replace('/', '')
        url = f"https://api.binance.com/api/v3/depth?symbol={symbol_clean}&limit={limit}"
        
        for attempt in range(Config.MAX_RETRIES):
            try:
                async with self.session.get(url, timeout=aiohttp.ClientTimeout(total=5)) as response:
                    if response.status == 200:
                        data = await response.json()
                        return {
                            'bids': [[float(price), float(amount)] for price, amount in data['bids']],
                            'asks': [[float(price), float(amount)] for price, amount in data['asks']],
                            'timestamp': int(time.time() * 1000),
                            'datetime': datetime.now(timezone.utc).isoformat(),
                            'symbol': symbol,
                            'data_source': DataSource.REST.value
                        }
                    else:
                        raise ccxt.NetworkError(f"HTTP {response.status}: {await response.text()}")
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                if attempt == Config.MAX_RETRIES - 1:
                    raise
                await asyncio.sleep(Config.INITIAL_RETRY_DELAY * (2 ** attempt))
        
        raise ccxt.NetworkError(f"Failed to fetch {symbol} after {Config.MAX_RETRIES} attempts")
    
    async def websocket_reconnect_loop(self, symbol: str):
        """Handle WebSocket reconnection with exponential backoff"""
        symbol_clean = symbol.replace('/', '').lower()
        reconnect_attempts = 0
        
        while reconnect_attempts < Config.MAX_WEBSOCKET_RECONNECT_ATTEMPTS:
            try:
                await self.start_websocket(symbol)
                # Reset reconnect attempts on successful connection
                reconnect_attempts = 0
                break
            except Exception as e:
                reconnect_attempts += 1
                self.websocket_reconnect_attempts[symbol] = reconnect_attempts
                
                if reconnect_attempts >= Config.MAX_WEBSOCKET_RECONNECT_ATTEMPTS:
                    logger.error(f"Max reconnection attempts reached for {symbol}")
                    break
                
                delay = Config.WEBSOCKET_RECONNECT_DELAY * (2 ** reconnect_attempts)
                logger.warning(f"WebSocket reconnection attempt {reconnect_attempts} for {symbol}. "
                              f"Retrying in {delay:.2f} seconds...")
                await asyncio.sleep(delay)
    
    async def start_websocket(self, symbol: str):
        """Start WebSocket connection for real-time order book updates"""
        symbol_clean = symbol.replace('/', '').lower()
        url = f"wss://stream.binance.com:9443/ws/{symbol_clean}@depth{Config.WEBSOCKET_DEPTH}@100ms"
        
        try:
            async with websockets.connect(url) as websocket:
                self.websocket_connections[symbol] = websocket
                logger.info(f"WebSocket connected for {symbol}")
                
                # Reset reconnect attempts on successful connection
                self.websocket_reconnect_attempts[symbol] = 0
                
                while symbol in self.websocket_connections:
                    try:
                        message = await asyncio.wait_for(websocket.recv(), timeout=30)
                        data = json.loads(message)
                        
                        # Process WebSocket order book update
                        order_book = {
                            'bids': [[float(bid[0]), float(bid[1])] for bid in data.get('bids', [])],
                            'asks': [[float(ask[0]), float(ask[1])] for ask in data.get('asks', [])],
                            'timestamp': data.get('E', int(time.time() * 1000)),
                            'datetime': datetime.fromtimestamp(data.get('E', time.time()) / 1000, timezone.utc).isoformat(),
                            'symbol': symbol,
                            'data_source': DataSource.WEBSOCKET.value
                        }
                        
                        self.websocket_data[symbol] = order_book
                        
                    except asyncio.TimeoutError:
                        logger.warning(f"WebSocket timeout for {symbol}, reconnecting...")
                        break
                    except websockets.ConnectionClosed:
                        logger.warning(f"WebSocket connection closed for {symbol}")
                        break
                    except Exception as e:
                        logger.error(f"WebSocket error for {symbol}: {e}")
                        await asyncio.sleep(1)
                        
        except Exception as e:
            logger.error(f"Failed to start WebSocket for {symbol}: {e}")
            raise
    
    def get_websocket_order_book(self, symbol: str) -> Optional[Dict]:
        """Get latest WebSocket order book data"""
        return self.websocket_data.get(symbol)
    
    async def fetch_order_book_batch_async(self, symbols: List[str]) -> Dict[str, Dict]:
        """Batch fetch order books with WebSocket fallback (async version)"""
        order_books = {}
        tasks = []
        
        for symbol in symbols:
            # Try to use WebSocket data first
            ws_data = self.get_websocket_order_book(symbol)
            if ws_data:
                order_books[symbol] = ws_data
                continue
            
            # Fallback to REST API for symbols without WebSocket data
            tasks.append(self.fetch_order_book_async(symbol, Config.ORDER_BOOK_DEPTH))
        
        # Execute all REST API calls concurrently
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Process results
            for i, result in enumerate(results):
                symbol = symbols[i]
                if isinstance(result, Exception):
                    logger.error(f"Failed to fetch {symbol}: {result}")
                    order_books[symbol] = None
                else:
                    order_books[symbol] = result
        
        return order_books
    
    async def start_all_websockets(self):
        """Start WebSocket connections for all symbols"""
        if not Config.WEBSOCKET_ENABLED:
            return
            
        tasks = []
        for symbol in Config.SYMBOLS:
            task = asyncio.create_task(self.websocket_reconnect_loop(symbol))
            self.websocket_tasks[symbol] = task
            tasks.append(task)
        
        await asyncio.gather(*tasks, return_exceptions=True)
    
    async def close_session(self):
        """Cleanup resources"""
        # Close WebSocket connections
        for symbol in list(self.websocket_connections.keys()):
            self.websocket_connections.pop(symbol, None)
        
        # Cancel WebSocket tasks
        for symbol, task in self.websocket_tasks.items():
            if not task.done():
                task.cancel()
        
        # Close HTTP session
        if self.session:
            await self.session.close()
        
        # Shutdown executor
        self.executor.shutdown(wait=False)

# ------------------------
# Enhanced OrderBookAnalyzer with All Methods
# ------------------------
class OrderBookAnalyzer:
    def __init__(self):
        self.historical_data = ThreadSafeDict()
        self.metrics = {
            'processing_times': ThreadSafeDeque(maxlen=1000),
            'error_count': 0,
            'last_processed': ThreadSafeDict()
        }
        self._metrics_lock = Lock()
    
    def compute_features(self, order_book: Dict, symbol: str) -> OrderBookFeatures:
        """Compute comprehensive order book features with latency tracking"""
        start_time = time.time()
        
        try:
            if order_book is None or 'bids' not in order_book or 'asks' not in order_book:
                return self._create_empty_features(symbol)
            
            bids = np.array(order_book['bids'], dtype=float)
            asks = np.array(order_book['asks'], dtype=float)
            
            if len(bids) == 0 or len(asks) == 0:
                return self._create_empty_features(symbol)
            
            # Basic price features
            best_bid, best_ask = bids[0, 0], asks[0, 0]
            spread = best_ask - best_bid
            mid_price = (best_bid + best_ask) / 2
            spread_ratio = spread / mid_price if mid_price > 0 else 0
            
            # Volume features
            top_n = min(Config.TOP_N_LEVELS, len(bids), len(asks))
            bid_volumes, ask_volumes = bids[:top_n, 1], asks[:top_n, 1]
            total_bid_volume, total_ask_volume = np.sum(bid_volumes), np.sum(ask_volumes)
            
            # Imbalance calculation
            imbalance = self._calculate_imbalance(total_bid_volume, total_ask_volume)
            
            # Weighted prices
            bid_weighted_price, ask_weighted_price = self._calculate_weighted_prices(
                bids, asks, top_n, total_bid_volume, total_ask_volume, mid_price
            )
            weighted_mid_price = (bid_weighted_price + ask_weighted_price) / 2
            
            # Depth and liquidity
            order_book_depth = self._calculate_order_book_depth(bids, asks, top_n)
            liquidity_concentration = self._calculate_liquidity_concentration(bids, asks, top_n)
            
            # Advanced metrics
            slope_ratio = self._calculate_slope_ratio(bids, asks, top_n)
            volatility = self._calculate_volatility_estimate(bids, asks, top_n)
            
            # Time-based features
            self._update_historical_data(symbol, imbalance, mid_price)
            imbalance_volatility = self._calculate_imbalance_volatility(symbol)
            normalized_imbalance = self._calculate_normalized_imbalance(symbol, imbalance)
            
            # Timestamp handling
            timestamp = self._parse_timestamp(order_book)
            
            # Calculate latency
            latency_ms = (time.time() - start_time) * 1000
            data_source = order_book.get('data_source', DataSource.REST.value)
            
            features = OrderBookFeatures(
                symbol=symbol, timestamp=timestamp, spread=spread, spread_ratio=spread_ratio,
                imbalance=imbalance, mid_price=mid_price, weighted_mid_price=weighted_mid_price,
                order_book_depth=order_book_depth, volatility=volatility, bid_volume=total_bid_volume,
                ask_volume=total_ask_volume, vwap_bid=bid_weighted_price, vwap_ask=ask_weighted_price,
                slope_ratio=slope_ratio, liquidity_concentration=liquidity_concentration,
                imbalance_volatility=imbalance_volatility, normalized_imbalance=normalized_imbalance,
                data_source=data_source, latency_ms=latency_ms
            )
            
            # Update metrics
            self._update_metrics(symbol, latency_ms)
            
            return features
            
        except Exception as e:
            logger.error(f"Error computing features for {symbol}: {e}")
            with self._metrics_lock:
                self.metrics['error_count'] += 1
            return self._create_empty_features(symbol)
    
    def _calculate_imbalance(self, bid_volume: float, ask_volume: float) -> float:
        """Calculate order book imbalance"""
        total_volume = bid_volume + ask_volume
        return (bid_volume - ask_volume) / total_volume if total_volume > 0 else 0
    
    def _calculate_weighted_prices(self, bids: np.ndarray, asks: np.ndarray, top_n: int,
                                 bid_volume: float, ask_volume: float, mid_price: float) -> Tuple[float, float]:
        """Calculate weighted average prices"""
        bid_weighted = np.sum(bids[:top_n, 0] * bids[:top_n, 1]) / bid_volume if bid_volume > 0 else mid_price
        ask_weighted = np.sum(asks[:top_n, 0] * asks[:top_n, 1]) / ask_volume if ask_volume > 0 else mid_price
        return bid_weighted, ask_weighted
    
    def _calculate_order_book_depth(self, bids: np.ndarray, asks: np.ndarray, top_n: int) -> float:
        """Calculate total order book depth in quote currency"""
        depth_bids = np.sum(bids[:top_n, 0] * bids[:top_n, 1])
        depth_asks = np.sum(asks[:top_n, 0] * asks[:top_n, 1])
        return (depth_bids + depth_asks) / 2
    
    def _calculate_liquidity_concentration(self, bids: np.ndarray, asks: np.ndarray, top_n: int) -> float:
        """Calculate liquidity concentration ratio"""
        if top_n < 3:
            return np.nan
            
        top3_bid = np.sum(bids[:3, 1])
        top3_ask = np.sum(asks[:3, 1])
        topn_bid = np.sum(bids[:top_n, 1])
        topn_ask = np.sum(asks[:top_n, 1])
        
        total_top3 = top3_bid + top3_ask
        total_topn = topn_bid + topn_ask
        
        return total_top3 / total_topn if total_topn > 0 else np.nan
    
    def _calculate_slope_ratio(self, bids: np.ndarray, asks: np.ndarray, top_n: int) -> float:
        """Calculate order book slope ratio"""
        if len(bids) < 2 or len(asks) < 2 or top_n < 2:
            return np.nan
            
        mid_price = (bids[0, 0] + asks[0, 0]) / 2
        
        # Bid slope
        bid_prices = (bids[:top_n, 0] - mid_price) / mid_price
        bid_cumulative = np.cumsum(bids[:top_n, 1])
        if bid_cumulative[-1] > 0:
            bid_cumulative /= bid_cumulative[-1]
        
        # Ask slope
        ask_prices = (asks[:top_n, 0] - mid_price) / mid_price
        ask_cumulative = np.cumsum(asks[:top_n, 1])
        if ask_cumulative[-1] > 0:
            ask_cumulative /= ask_cumulative[-1]
        
        try:
            bid_slope = np.polyfit(bid_prices, bid_cumulative, 1)[0]
            ask_slope = np.polyfit(ask_prices, ask_cumulative, 1)[0]
            return bid_slope / ask_slope if ask_slope != 0 else np.nan
        except:
            return np.nan
    
    def _calculate_volatility_estimate(self, bids: np.ndarray, asks: np.ndarray, top_n: int) -> float:
        """Estimate volatility from order book shape"""
        slope_ratio = self._calculate_slope_ratio(bids, asks, top_n)
        if np.isnan(slope_ratio):
            return np.nan
        return abs(slope_ratio - 1)  # Simple volatility proxy
    
    def _update_historical_data(self, symbol: str, imbalance: float, mid_price: float):
        """Maintain historical data for normalization"""
        if symbol not in self.historical_data:
            self.historical_data[symbol] = {
                'imbalances': ThreadSafeDeque(maxlen=Config.NORMALIZATION_WINDOW),
                'mid_prices': ThreadSafeDeque(maxlen=Config.NORMALIZATION_WINDOW),
                'timestamps': ThreadSafeDeque(maxlen=Config.NORMALIZATION_WINDOW)
            }
        
        data = self.historical_data[symbol]
        data['imbalances'].append(imbalance)
        data['mid_prices'].append(mid_price)
        data['timestamps'].append(time.time())
    
    def _calculate_imbalance_volatility(self, symbol: str) -> float:
        """Calculate rolling imbalance volatility"""
        if symbol not in self.historical_data:
            return np.nan
            
        data = self.historical_data[symbol]
        imbalances = list(data['imbalances'])
        
        if len(imbalances) < Config.VOLATILITY_WINDOW:
            return np.nan
            
        recent_imbalances = imbalances[-Config.VOLATILITY_WINDOW:]
        return float(np.std(recent_imbalances))
    
    def _calculate_normalized_imbalance(self, symbol: str, current_imbalance: float) -> float:
        """Calculate z-score normalized imbalance"""
        if symbol not in self.historical_data:
            return np.nan
            
        data = self.historical_data[symbol]
        imbalances = list(data['imbalances'])
        
        if len(imbalances) < Config.NORMALIZATION_WINDOW:
            return np.nan
            
        recent_imbalances = imbalances[-Config.NORMALIZATION_WINDOW:]
        mean = np.mean(recent_imbalances)
        std = np.std(recent_imbalances)
        
        return (current_imbalance - mean) / std if std > 0 else 0
    
    def _parse_timestamp(self, order_book: Dict) -> datetime:
        """Parse timestamp from order book data"""
        timestamp = order_book.get('datetime')
        if timestamp and isinstance(timestamp, str):
            return datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
        
        ts_ms = order_book.get('timestamp', time.time() * 1000)
        return datetime.fromtimestamp(ts_ms / 1000, timezone.utc)
    
    def _update_metrics(self, symbol: str, latency_ms: float):
        """Update performance metrics"""
        self.metrics['processing_times'].append(latency_ms)
        self.metrics['last_processed'][symbol] = time.time()
    
    def get_metrics(self) -> Dict:
        """Get current performance metrics"""
        processing_times = list(self.metrics['processing_times'])
        avg_latency = np.mean(processing_times) if processing_times else 0
        max_latency = np.max(processing_times) if processing_times else 0
        
        return {
            'avg_processing_latency_ms': avg_latency,
            'max_processing_latency_ms': max_latency,
            'total_processed': len(processing_times),
            'error_count': self.metrics['error_count'],
            'last_processed': dict(self.metrics['last_processed'])
        }
    
    def _create_empty_features(self, symbol: str) -> OrderBookFeatures:
        """Create empty features container"""
        return OrderBookFeatures(
            symbol=symbol,
            timestamp=datetime.now(timezone.utc),
            spread=np.nan,
            spread_ratio=np.nan,
            imbalance=np.nan,
            mid_price=np.nan,
            weighted_mid_price=np.nan,
            order_book_depth=np.nan,
            volatility=np.nan,
            bid_volume=np.nan,
            ask_volume=np.nan,
            vwap_bid=np.nan,
            vwap_ask=np.nan,
            slope_ratio=np.nan,
            liquidity_concentration=np.nan,
            imbalance_volatility=np.nan,
            normalized_imbalance=np.nan,
            data_source='error',
            latency_ms=np.nan
        )
    
    def cleanup_old_data(self, max_age_days: int = 7):
        """Clean up historical data for symbols that haven't been updated"""
        current_time = time.time()
        cutoff_time = current_time - (max_age_days * 24 * 3600)
        
        symbols_to_remove = []
        for symbol, data in self.historical_data.items():
            timestamps = list(data['timestamps'])
            if timestamps and max(timestamps) < cutoff_time:
                symbols_to_remove.append(symbol)
        
        for symbol in symbols_to_remove:
            self.historical_data.pop(symbol, None)
            logger.info(f"Cleaned up historical data for {symbol}")

# ------------------------
# Enhanced DataPersistence Implementation
# ------------------------
class DataPersistence:
    def __init__(self):
        self.db_path = Config.DB_PATH
        self.parquet_path = Path(Config.PARQUET_PATH)
        self.parquet_path.mkdir(parents=True, exist_ok=True)
        self._init_database()
        self._batch_buffer = []
        self._batch_lock = Lock()
    
    def _init_database(self):
        """Initialize SQLite database with proper schema"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
            CREATE TABLE IF NOT EXISTS orderbook_features (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                timestamp DATETIME NOT NULL,
                spread REAL,
                spread_ratio REAL,
                imbalance REAL,
                mid_price REAL,
                weighted_mid_price REAL,
                order_book_depth REAL,
                volatility REAL,
                bid_volume REAL,
                ask_volume REAL,
                vwap_bid REAL,
                vwap_ask REAL,
                slope_ratio REAL,
                liquidity_concentration REAL,
                imbalance_volatility REAL,
                normalized_imbalance REAL,
                data_source TEXT,
                latency_ms REAL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            ''')
            
            # Create indexes for performance
            cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_symbol_timestamp 
            ON orderbook_features (symbol, timestamp)
            ''')
            
            cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_timestamp 
            ON orderbook_features (timestamp)
            ''')
            
            # Create cleanup trigger for old data
            cursor.execute('''
            CREATE TRIGGER IF NOT EXISTS cleanup_old_data
            AFTER INSERT ON orderbook_features
            BEGIN
                DELETE FROM orderbook_features 
                WHERE timestamp < datetime('now', ?);
            END;
            ''', (f'-{Config.HISTORICAL_DATA_RETENTION_DAYS} days',))
            
            conn.commit()
            conn.close()
            logger.info("Database initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
    
    def _get_db_connection(self) -> sqlite3.Connection:
        """Get a database connection with proper settings"""
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")  # Enable Write-Ahead Logging
        conn.execute("PRAGMA synchronous=NORMAL")  # Balance between safety and performance
        return conn
    
    def save_to_sqlite(self, features: OrderBookFeatures):
        """Save features to SQLite database (batch operation)"""
        with self._batch_lock:
            self._batch_buffer.append(features)
            
            # Flush buffer if it reaches the batch size
            if len(self._batch_buffer) >= Config.DB_BATCH_SIZE:
                self._flush_sqlite_buffer()
    
    def _flush_sqlite_buffer(self):
        """Flush the batch buffer to SQLite"""
        if not self._batch_buffer:
            return
            
        try:
            conn = self._get_db_connection()
            cursor = conn.cursor()
            
            # Prepare batch insert
            values = []
            for features in self._batch_buffer:
                values.append((
                    features.symbol,
                    features.timestamp,
                    features.spread,
                    features.spread_ratio,
                    features.imbalance,
                    features.mid_price,
                    features.weighted_mid_price,
                    features.order_book_depth,
                    features.volatility,
                    features.bid_volume,
                    features.ask_volume,
                    features.vwap_bid,
                    features.vwap_ask,
                    features.slope_ratio,
                    features.liquidity_concentration,
                    features.imbalance_volatility,
                    features.normalized_imbalance,
                    features.data_source,
                    features.latency_ms
                ))
            
            # Execute batch insert
            cursor.executemany('''
            INSERT INTO orderbook_features 
            (symbol, timestamp, spread, spread_ratio, imbalance, mid_price, weighted_mid_price, 
             order_book_depth, volatility, bid_volume, ask_volume, vwap_bid, vwap_ask, 
             slope_ratio, liquidity_concentration, imbalance_volatility, normalized_imbalance,
             data_source, latency_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', values)
            
            conn.commit()
            conn.close()
            
            logger.debug(f"Flushed {len(self._batch_buffer)} records to SQLite")
            self._batch_buffer.clear()
            
        except Exception as e:
            logger.error(f"Error flushing to SQLite: {e}")
            # Keep the buffer intact for retry
    
    def save_to_parquet(self, features_list: List[OrderBookFeatures]):
        """Save features to Parquet format for ML training"""
        if not features_list:
            return
            
        try:
            # Convert to DataFrame
            data = [f.to_dict() for f in features_list]
            df = pd.DataFrame(data)
            
            # Ensure timestamp is proper datetime
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # Group by symbol and date for partitioning
            df['date'] = df['timestamp'].dt.date
            
            for (symbol, date), group in df.groupby(['symbol', 'date']):
                symbol_clean = symbol.replace('/', '_')
                date_str = date.strftime('%Y%m%d')
                
                file_path = self.parquet_path / f"{symbol_clean}_{date_str}.parquet"
                
                # Append to existing file or create new
                if file_path.exists():
                    existing_table = pq.read_table(file_path)
                    existing_df = existing_table.to_pandas()
                    combined_df = pd.concat([existing_df, group], ignore_index=True)
                    table = pa.Table.from_pandas(combined_df)
                else:
                    table = pa.Table.from_pandas(group)
                
                pq.write_table(table, file_path)
                
            logger.info(f"Saved {len(features_list)} records to Parquet")
            
        except Exception as e:
            logger.error(f"Error saving to Parquet: {e}")
    
    def get_recent_data(self, symbol: str, hours: int = 24) -> pd.DataFrame:
        """Retrieve recent data for analysis"""
        try:
            conn = sqlite3.connect(self.db_path)
            query = '''
            SELECT * FROM orderbook_features 
            WHERE symbol = ? AND timestamp >= datetime('now', ?)
            ORDER BY timestamp DESC
            '''
            df = pd.read_sql_query(query, conn, params=[symbol, f'-{hours} hours'])
            conn.close()
            return df
        except Exception as e:
            logger.error(f"Error retrieving data: {e}")
            return pd.DataFrame()
    
    def flush_all(self):
        """Flush any remaining data in buffers"""
        with self._batch_lock:
            if self._batch_buffer:
                self._flush_sqlite_buffer()

# ------------------------
# Complete DataHandler with Health Monitoring
# ------------------------
class DataHandler:
    def __init__(self):
        self.client = BinanceOrderBookClient()
        self.analyzer = OrderBookAnalyzer()
        self.persistence = DataPersistence()
        self.features_buffer = ThreadSafeDeque(maxlen=Config.MAX_BUFFER_SIZE)
        self.last_persist_time = time.time()
        self.last_health_check = time.time()
        self.last_data_cleanup = time.time()
        self.running = False
        self.health_stats = {
            'total_processed': 0,
            'total_errors': 0,
            'start_time': time.time(),
            'symbol_stats': ThreadSafeDict()
        }
        
        # Setup signal handling for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully"""
        logger.info(f"Received signal {signum}, shutting down...")
        self.stop()
    
    async def initialize(self):
        """Initialize WebSocket connections"""
        if Config.WEBSOCKET_ENABLED:
            logger.info("Starting WebSocket connections...")
            await self.client.start_all_websockets()
    
    async def fetch_features_for_symbols(self, symbols: List[str]) -> Dict[str, OrderBookFeatures]:
        """Fetch and process features for multiple symbols"""
        order_books = await self.client.fetch_order_book_batch_async(symbols)
        features_dict = {}
        
        for symbol, order_book in order_books.items():
            if order_book is not None:
                features = self.analyzer.compute_features(order_book, symbol)
                features_dict[symbol] = features
                self.features_buffer.append(features)
                
                # Update health statistics
                self._update_health_stats(symbol, features)
        
        # Check if buffer needs to be persisted
        self._persist_if_needed()
        
        # Check system health
        self._check_health()
        
        # Clean up old data periodically
        self._cleanup_old_data()
        
        return features_dict
    
    def _update_health_stats(self, symbol: str, features: OrderBookFeatures):
        """Update health monitoring statistics"""
        self.health_stats['total_processed'] += 1
        
        if symbol not in self.health_stats['symbol_stats']:
            self.health_stats['symbol_stats'][symbol] = {
                'count': 0,
                'last_latency': 0,
                'avg_latency': 0
            }
        
        stats = self.health_stats['symbol_stats'][symbol]
        stats['count'] += 1
        stats['last_latency'] = features.latency_ms
        
        # Update running average latency
        if stats['avg_latency'] == 0:
            stats['avg_latency'] = features.latency_ms
        else:
            stats['avg_latency'] = (stats['avg_latency'] * 0.9 + features.latency_ms * 0.1)
    
    def _persist_if_needed(self):
        """Persist data if interval reached or buffer full"""
        current_time = time.time()
        buffer_full = len(self.features_buffer) >= Config.MAX_BUFFER_SIZE
        
        if (current_time - self.last_persist_time >= Config.PERSIST_INTERVAL) or buffer_full:
            features_to_persist = []
            while self.features_buffer:
                try:
                    features_to_persist.append(self.features_buffer.popleft())
                except IndexError:
                    break
            
            if features_to_persist:
                # Save to both SQLite and Parquet
                for features in features_to_persist:
                    self.persistence.save_to_sqlite(features)
                
                self.persistence.save_to_parquet(features_to_persist)
                
                logger.info(f"Persisted {len(features_to_persist)} records "
                           f"(buffer full: {buffer_full})")
                
                self.last_persist_time = current_time
    
    def _check_health(self):
        """Perform system health check"""
        current_time = time.time()
        if current_time - self.last_health_check >= Config.HEALTH_CHECK_INTERVAL:
            metrics = self.analyzer.get_metrics()
            
            health_status = {
                'uptime_seconds': current_time - self.health_stats['start_time'],
                'total_processed': self.health_stats['total_processed'],
                'processing_latency_ms': metrics['avg_processing_latency_ms'],
                'error_rate': self.health_stats['total_errors'] / max(1, self.health_stats['total_processed']),
                'buffer_size': len(self.features_buffer),
                'symbol_stats': dict(self.health_stats['symbol_stats'])
            }
            
            logger.info(f"Health check: {json.dumps(health_status, indent=2, default=str)}")
            self.last_health_check = current_time
            
            # Check for critical issues
            if health_status['error_rate'] > 0.1:
                logger.error("High error rate detected!")
            if health_status['processing_latency_ms'] > 1000:
                logger.warning("High processing latency detected!")
    
    def _cleanup_old_data(self):
        """Clean up old historical data periodically"""
        current_time = time.time()
        if current_time - self.last_data_cleanup >= 3600:  # Clean up every hour
            self.analyzer.cleanup_old_data(Config.HISTORICAL_DATA_RETENTION_DAYS)
            self.last_data_cleanup = current_time
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert buffer to DataFrame for ML consumption"""
        if not self.features_buffer:
            return pd.DataFrame()
        
        data = []
        for i in range(len(self.features_buffer)):
            try:
                data.append(self.features_buffer[i].to_dict())
            except IndexError:
                break
        
        df = pd.DataFrame(data)
        
        # Add technical features for ML
        df = self._add_ml_features(df)
        
        return df
    
    def _add_ml_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add additional features for machine learning"""
        if len(df) == 0:
            return df
        
        # Group by symbol and add time-based features
        enhanced_dfs = []
        for symbol, group in df.groupby('symbol'):
            group = group.sort_values('timestamp')
            
            # Price momentum
            group['price_change'] = group['mid_price'].pct_change()
            group['price_acceleration'] = group['price_change'].diff()
            
            # Volume features
            group['volume_ratio'] = group['bid_volume'] / group['ask_volume']
            group['volume_imbalance_change'] = group['imbalance'].diff()
            
            # Spread features
            group['spread_change'] = group['spread'].pct_change()
            group['spread_volatility'] = group['spread'].rolling(10).std()
            
            enhanced_dfs.append(group)
        
        return pd.concat(enhanced_dfs, ignore_index=True)
    
    def get_historical_features(self, symbol: str, lookback_hours: int = 24) -> pd.DataFrame:
        """Get historical features for training"""
        return self.persistence.get_recent_data(symbol, lookback_hours)
    
    async def run_continuous(self):
        """Main continuous data collection loop"""
        await self.initialize()
        self.running = True
        
        logger.info("Starting continuous data collection...")
        logger.info(f"Monitoring symbols: {Config.SYMBOLS}")
        logger.info(f"WebSocket enabled: {Config.WEBSOCKET_ENABLED}")
        
        try:
            while self.running:
                iteration_start = time.time()
                
                # Fetch and process data
                features = await self.fetch_features_for_symbols(Config.SYMBOLS)
                
                # Apply adaptive thresholds
                self._apply_adaptive_thresholds(features)
                
                # Calculate sleep time to maintain rate
                processing_time = time.time() - iteration_start
                sleep_time = max(0, Config.UPDATE_INTERVAL - processing_time)
                
                if sleep_time > 0:
                    await asyncio.sleep(sleep_time)
                    
        except Exception as e:
            logger.error(f"Error in continuous data collection: {e}", exc_info=True)
        finally:
            await self.shutdown()
    
    def _apply_adaptive_thresholds(self, features: Dict[str, OrderBookFeatures]):
        """Apply adaptive trading thresholds based on market conditions"""
        current_time = time.time()
        
        for symbol, feat in features.items():
            if not np.isnan(feat.spread_ratio):
                # Dynamic spread threshold
                spread_threshold = self._calculate_dynamic_threshold(symbol, 'spread_ratio')
                
                if feat.spread_ratio > spread_threshold * Config.ADAPTIVE_THRESHOLD_FACTOR:
                    logger.warning(f"Wide spread detected for {symbol}: {feat.spread_ratio:.6f} "
                                  f"(threshold: {spread_threshold:.6f})")
            
            # Imbalance-based alerts
            if not np.isnan(feat.normalized_imbalance) and abs(feat.normalized_imbalance) > 2.0:
                logger.info(f"Significant imbalance for {symbol}: {feat.normalized_imbalance:.2f}σ")
    
    def _calculate_dynamic_threshold(self, symbol: str, metric: str) -> float:
        """Calculate dynamic threshold based on recent history"""
        # Simple implementation - in production, use more sophisticated statistical methods
        historical_data = self.get_historical_features(symbol, 1)  # Last hour
        
        if len(historical_data) > 10:
            values = historical_data[metric].dropna()
            if len(values) > 0:
                return np.mean(values) + 2 * np.std(values)
        
        return 0.01  # Default threshold
    
    async def shutdown(self):
        """Graceful shutdown"""
        self.running = False
        logger.info("Shutting down data handler...")
        
        # Persist any remaining data
        if self.features_buffer:
            self._persist_if_needed()
        
        # Flush any remaining database operations
        self.persistence.flush_all()
        
        # Close connections
        await self.client.close_session()
        
        logger.info("Shutdown complete")
    
    def stop(self):
        """Stop the data handler"""
        self.running = False

# ------------------------
# Main Application
# ------------------------
async def main():
    """Main application entry point"""
    handler = DataHandler()
    
    try:
        await handler.run_continuous()
    except KeyboardInterrupt:
        logger.info("Application stopped by user")
    except Exception as e:
        logger.error(f"Application error: {e}", exc_info=True)
    finally:
        await handler.shutdown()

if __name__ == "__main__":
    asyncio.run(main())