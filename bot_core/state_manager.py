# state_manager.py (Enhanced Version)
import sqlite3
import os
import time
import json
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime, timedelta
import logging
from pathlib import Path
import pandas as pd
import numpy as np

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class StateManager:
    def __init__(self, db_path: str = 'data/trades.db'):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")  # Enable Write-Ahead Logging
        self.conn.execute("PRAGMA foreign_keys=ON")   # Enable foreign key support
        self.create_tables()
        logger.info(f"StateManager initialized with database: {db_path}")

    def create_tables(self) -> None:
        """Create all necessary database tables with proper schema"""
        cursor = self.conn.cursor()
        
        # Trades table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL CHECK(side IN ('long', 'short')),
                entry_price REAL NOT NULL,
                close_price REAL,
                amount REAL NOT NULL,
                leverage INTEGER NOT NULL DEFAULT 1,
                atr REAL NOT NULL,
                sl_price REAL,
                tp_price REAL,
                pnl_pct REAL,
                pnl_abs REAL,
                status TEXT NOT NULL CHECK(status IN ('OPEN', 'CLOSED', 'CANCELLED')),
                open_timestamp INTEGER NOT NULL,
                close_timestamp INTEGER,
                strategy TEXT,
                confidence REAL,
                risk_score REAL,
                metadata TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Portfolio history table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS portfolio_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp INTEGER NOT NULL,
                total_value REAL NOT NULL,
                cash_value REAL NOT NULL,
                position_value REAL NOT NULL,
                open_pnl REAL NOT NULL,
                closed_pnl REAL NOT NULL,
                drawdown_pct REAL NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Market data cache table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS market_data_cache (
                symbol TEXT NOT NULL,
                timestamp INTEGER NOT NULL,
                data_type TEXT NOT NULL,
                data TEXT NOT NULL,
                expires_at INTEGER NOT NULL,
                PRIMARY KEY (symbol, data_type),
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Strategy state table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS strategy_state (
                strategy_id TEXT PRIMARY KEY,
                state_data TEXT NOT NULL,
                last_updated INTEGER NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create indexes for performance
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_trades_status ON trades(status)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_trades_symbol ON trades(symbol)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_trades_timestamp ON trades(open_timestamp)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_portfolio_timestamp ON portfolio_history(timestamp)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_market_data_expires ON market_data_cache(expires_at)')
        
        self.conn.commit()
        logger.info("Database tables created successfully")

    def add_trade(self, symbol: str, side: str, entry_price: float, amount: float, 
                 leverage: int, atr: float, sl_price: Optional[float] = None, 
                 tp_price: Optional[float] = None, strategy: Optional[str] = None,
                 confidence: Optional[float] = None, risk_score: Optional[float] = None,
                 metadata: Optional[Dict] = None) -> int:
        """
        Add a new trade to the database
        
        Returns:
        int: Trade ID
        """
        try:
            cursor = self.conn.cursor()
            timestamp = int(time.time())
            metadata_json = json.dumps(metadata) if metadata else None
            
            cursor.execute('''
                INSERT INTO trades 
                (symbol, side, entry_price, amount, leverage, atr, sl_price, tp_price, 
                 status, open_timestamp, strategy, confidence, risk_score, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (symbol, side, entry_price, amount, leverage, atr, sl_price, tp_price, 
                 'OPEN', timestamp, strategy, confidence, risk_score, metadata_json))
            
            self.conn.commit()
            trade_id = cursor.lastrowid
            logger.info(f"Added new trade: {trade_id} for {symbol} {side} at {entry_price}")
            return trade_id
            
        except Exception as e:
            logger.error(f"Error adding trade: {e}")
            self.conn.rollback()
            raise

    def update_trade(self, trade_id: int, **kwargs) -> bool:
        """Update trade information with dynamic fields"""
        try:
            if not kwargs:
                return True
                
            set_clause = []
            values = []
            
            for key, value in kwargs.items():
                if key == 'metadata' and isinstance(value, dict):
                    set_clause.append(f"{key} = ?")
                    values.append(json.dumps(value))
                else:
                    set_clause.append(f"{key} = ?")
                    values.append(value)
            
            values.append(trade_id)
            set_clause.append("updated_at = CURRENT_TIMESTAMP")
            
            query = f"UPDATE trades SET {', '.join(set_clause)} WHERE id = ?"
            cursor = self.conn.cursor()
            cursor.execute(query, values)
            self.conn.commit()
            
            if cursor.rowcount > 0:
                logger.debug(f"Updated trade {trade_id}: {kwargs}")
                return True
            return False
            
        except Exception as e:
            logger.error(f"Error updating trade {trade_id}: {e}")
            self.conn.rollback()
            return False

    def update_sl_price(self, trade_id: int, sl_price: float) -> bool:
        """Update stop loss price for a trade"""
        return self.update_trade(trade_id, sl_price=sl_price)

    def update_tp_price(self, trade_id: int, tp_price: float) -> bool:
        """Update take profit price for a trade"""
        return self.update_trade(trade_id, tp_price=tp_price)

    def close_trade(self, trade_id: int, close_price: float, pnl_pct: Optional[float] = None, 
                   pnl_abs: Optional[float] = None) -> bool:
        """Close a trade and record P&L"""
        try:
            cursor = self.conn.cursor()
            timestamp = int(time.time())
            
            # If P&L not provided, calculate it
            if pnl_pct is None or pnl_abs is None:
                trade = self.get_trade(trade_id)
                if trade:
                    if pnl_pct is None:
                        if trade['side'] == 'long':
                            pnl_pct = (close_price - trade['entry_price']) / trade['entry_price']
                        else:
                            pnl_pct = (trade['entry_price'] - close_price) / trade['entry_price']
                    
                    if pnl_abs is None:
                        pnl_abs = pnl_pct * trade['amount'] * trade['entry_price']
            
            cursor.execute('''
                UPDATE trades
                SET status = 'CLOSED', close_price = ?, close_timestamp = ?, 
                    pnl_pct = ?, pnl_abs = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
            ''', (close_price, timestamp, pnl_pct, pnl_abs, trade_id))
            
            self.conn.commit()
            
            if cursor.rowcount > 0:
                logger.info(f"Closed trade {trade_id} at {close_price}, P&L: {pnl_pct:.2%}")
                return True
            return False
            
        except Exception as e:
            logger.error(f"Error closing trade {trade_id}: {e}")
            self.conn.rollback()
            return False

    def cancel_trade(self, trade_id: int) -> bool:
        """Mark a trade as cancelled"""
        return self.update_trade(trade_id, status='CANCELLED')

    def get_trade(self, trade_id: int) -> Optional[Dict]:
        """Get a specific trade by ID"""
        try:
            cursor = self.conn.cursor()
            cursor.row_factory = sqlite3.Row
            cursor.execute("SELECT * FROM trades WHERE id = ?", (trade_id,))
            row = cursor.fetchone()
            return dict(row) if row else None
        except Exception as e:
            logger.error(f"Error getting trade {trade_id}: {e}")
            return None

    def get_open_trades(self, symbol: Optional[str] = None) -> List[Dict]:
        """Get all open trades, optionally filtered by symbol"""
        try:
            cursor = self.conn.cursor()
            cursor.row_factory = sqlite3.Row
            
            if symbol:
                cursor.execute("SELECT * FROM trades WHERE status = 'OPEN' AND symbol = ?", (symbol,))
            else:
                cursor.execute("SELECT * FROM trades WHERE status = 'OPEN'")
            
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
        except Exception as e:
            logger.error(f"Error getting open trades: {e}")
            return []

    def get_closed_trades(self, limit: int = 100, symbol: Optional[str] = None) -> List[Dict]:
        """Get recently closed trades"""
        try:
            cursor = self.conn.cursor()
            cursor.row_factory = sqlite3.Row
            
            if symbol:
                cursor.execute('''
                    SELECT * FROM trades 
                    WHERE status = 'CLOSED' AND symbol = ?
                    ORDER BY close_timestamp DESC 
                    LIMIT ?
                ''', (symbol, limit))
            else:
                cursor.execute('''
                    SELECT * FROM trades 
                    WHERE status = 'CLOSED' 
                    ORDER BY close_timestamp DESC 
                    LIMIT ?
                ''', (limit,))
            
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
        except Exception as e:
            logger.error(f"Error getting closed trades: {e}")
            return []

    def get_trade_stats(self, symbol: Optional[str] = None) -> Dict[str, Any]:
        """Get statistics for trades"""
        try:
            cursor = self.conn.cursor()
            
            where_clause = "WHERE symbol = ?" if symbol else ""
            params = (symbol,) if symbol else ()
            
            # Total trades
            cursor.execute(f"SELECT COUNT(*) FROM trades {where_clause}", params)
            total_trades = cursor.fetchone()[0]
            
            # Open trades
            cursor.execute(f"SELECT COUNT(*) FROM trades WHERE status = 'OPEN' {where_clause}", params)
            open_trades = cursor.fetchone()[0]
            
            # Win rate
            cursor.execute(f'''
                SELECT 
                    COUNT(*) as total,
                    SUM(CASE WHEN pnl_pct > 0 THEN 1 ELSE 0 END) as wins,
                    AVG(pnl_pct) as avg_pnl,
                    SUM(pnl_abs) as total_pnl
                FROM trades 
                WHERE status = 'CLOSED' {where_clause}
            ''', params)
            
            stats = cursor.fetchone()
            total_closed = stats[0] if stats[0] else 0
            wins = stats[1] if stats[1] else 0
            win_rate = wins / total_closed if total_closed > 0 else 0
            avg_pnl = stats[2] if stats[2] else 0
            total_pnl = stats[3] if stats[3] else 0
            
            return {
                'total_trades': total_trades,
                'open_trades': open_trades,
                'closed_trades': total_closed,
                'win_rate': win_rate,
                'avg_pnl_pct': avg_pnl,
                'total_pnl_abs': total_pnl,
                'symbol': symbol or 'all'
            }
            
        except Exception as e:
            logger.error(f"Error getting trade stats: {e}")
            return {}

    def save_portfolio_snapshot(self, total_value: float, cash_value: float, 
                               position_value: float, open_pnl: float, 
                               closed_pnl: float, drawdown_pct: float) -> bool:
        """Save portfolio snapshot to history"""
        try:
            cursor = self.conn.cursor()
            timestamp = int(time.time())
            
            cursor.execute('''
                INSERT INTO portfolio_history 
                (timestamp, total_value, cash_value, position_value, open_pnl, closed_pnl, drawdown_pct)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (timestamp, total_value, cash_value, position_value, open_pnl, closed_pnl, drawdown_pct))
            
            self.conn.commit()
            return True
            
        except Exception as e:
            logger.error(f"Error saving portfolio snapshot: {e}")
            self.conn.rollback()
            return False

    def get_portfolio_history(self, hours: int = 24) -> List[Dict]:
        """Get portfolio history for specified period"""
        try:
            cursor = self.conn.cursor()
            cursor.row_factory = sqlite3.Row
            since_timestamp = int(time.time()) - (hours * 3600)
            
            cursor.execute('''
                SELECT * FROM portfolio_history 
                WHERE timestamp >= ? 
                ORDER BY timestamp ASC
            ''', (since_timestamp,))
            
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
        except Exception as e:
            logger.error(f"Error getting portfolio history: {e}")
            return []

    def cache_market_data(self, symbol: str, data_type: str, data: Any, ttl: int = 300) -> bool:
        """Cache market data with time-to-live"""
        try:
            cursor = self.conn.cursor()
            timestamp = int(time.time())
            expires_at = timestamp + ttl
            data_json = json.dumps(data)
            
            cursor.execute('''
                INSERT OR REPLACE INTO market_data_cache 
                (symbol, data_type, timestamp, data, expires_at)
                VALUES (?, ?, ?, ?, ?)
            ''', (symbol, data_type, timestamp, data_json, expires_at))
            
            self.conn.commit()
            return True
            
        except Exception as e:
            logger.error(f"Error caching market data: {e}")
            self.conn.rollback()
            return False

    def get_cached_market_data(self, symbol: str, data_type: str) -> Optional[Any]:
        """Get cached market data if not expired"""
        try:
            cursor = self.conn.cursor()
            current_time = int(time.time())
            
            cursor.execute('''
                SELECT data FROM market_data_cache 
                WHERE symbol = ? AND data_type = ? AND expires_at > ?
            ''', (symbol, data_type, current_time))
            
            row = cursor.fetchone()
            if row:
                return json.loads(row[0])
            return None
            
        except Exception as e:
            logger.error(f"Error getting cached market data: {e}")
            return None

    def cleanup_expired_cache(self) -> int:
        """Clean up expired cache entries and return count removed"""
        try:
            cursor = self.conn.cursor()
            current_time = int(time.time())
            
            cursor.execute('DELETE FROM market_data_cache WHERE expires_at <= ?', (current_time,))
            removed_count = cursor.rowcount
            self.conn.commit()
            
            if removed_count > 0:
                logger.debug(f"Cleaned up {removed_count} expired cache entries")
                
            return removed_count
            
        except Exception as e:
            logger.error(f"Error cleaning up cache: {e}")
            self.conn.rollback()
            return 0

    def save_strategy_state(self, strategy_id: str, state_data: Dict) -> bool:
        """Save strategy state"""
        try:
            cursor = self.conn.cursor()
            timestamp = int(time.time())
            state_json = json.dumps(state_data)
            
            cursor.execute('''
                INSERT OR REPLACE INTO strategy_state 
                (strategy_id, state_data, last_updated)
                VALUES (?, ?, ?)
            ''', (strategy_id, state_json, timestamp))
            
            self.conn.commit()
            return True
            
        except Exception as e:
            logger.error(f"Error saving strategy state: {e}")
            self.conn.rollback()
            return False

    def get_strategy_state(self, strategy_id: str) -> Optional[Dict]:
        """Get strategy state"""
        try:
            cursor = self.conn.cursor()
            cursor.execute('SELECT state_data FROM strategy_state WHERE strategy_id = ?', (strategy_id,))
            row = cursor.fetchone()
            return json.loads(row[0]) if row else None
        except Exception as e:
            logger.error(f"Error getting strategy state: {e}")
            return None

    def export_trades_to_csv(self, file_path: str, days: int = 30) -> bool:
        """Export trades to CSV file"""
        try:
            since_timestamp = int(time.time()) - (days * 24 * 3600)
            cursor = self.conn.cursor()
            cursor.row_factory = sqlite3.Row
            
            cursor.execute('''
                SELECT * FROM trades 
                WHERE open_timestamp >= ?
                ORDER BY open_timestamp DESC
            ''', (since_timestamp,))
            
            rows = cursor.fetchall()
            df = pd.DataFrame([dict(row) for row in rows])
            
            if not df.empty:
                df.to_csv(file_path, index=False)
                logger.info(f"Exported {len(df)} trades to {file_path}")
                return True
            return False
            
        except Exception as e:
            logger.error(f"Error exporting trades to CSV: {e}")
            return False

    def backup_database(self, backup_path: str) -> bool:
        """Create a backup of the database"""
        try:
            # Create backup directory if it doesn't exist
            os.makedirs(os.path.dirname(backup_path), exist_ok=True)
            
            # Use SQLite backup API
            backup_conn = sqlite3.connect(backup_path)
            with backup_conn:
                self.conn.backup(backup_conn)
            backup_conn.close()
            
            logger.info(f"Database backed up to {backup_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error backing up database: {e}")
            return False

    def close(self) -> None:
        """Close database connection"""
        try:
            self.conn.close()
            logger.info("Database connection closed")
        except Exception as e:
            logger.error(f"Error closing database: {e}")

    def __del__(self) -> None:
        """Destructor to ensure proper cleanup"""
        self.close()

# Example usage
if __name__ == "__main__":
    # Initialize state manager
    state_mgr = StateManager('data/trading_db.sqlite')
    
    # Add a sample trade
    trade_id = state_mgr.add_trade(
        symbol='BTC/USDT',
        side='long',
        entry_price=50000.0,
        amount=0.1,
        leverage=3,
        atr=1500.0,
        sl_price=48500.0,
        tp_price=52000.0,
        strategy='momentum',
        confidence=0.75,
        risk_score=0.2
    )
    
    print(f"Created trade with ID: {trade_id}")
    
    # Get open trades
    open_trades = state_mgr.get_open_trades()
    print(f"Open trades: {len(open_trades)}")
    
    # Get trade statistics
    stats = state_mgr.get_trade_stats()
    print(f"Trade stats: {stats}")
    
    # Close the trade
    state_mgr.close_trade(trade_id, close_price=51000.0, pnl_pct=0.02, pnl_abs=100.0)
    
    # Close connection
    state_mgr.close()