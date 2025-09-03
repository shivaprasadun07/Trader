# bot_core/telegram_handler.py (Enhanced Version)
import httpx
import asyncio
import json
import logging
from typing import Dict, List, Optional, Any, Union
from datetime import datetime, timedelta
from enum import Enum
import time
from dataclasses import dataclass
import traceback
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class MessagePriority(Enum):
    LOW = 1
    NORMAL = 2
    HIGH = 3
    CRITICAL = 4

class MessageType(Enum):
    TRADE_ALERT = "trade_alert"
    PERFORMANCE_UPDATE = "performance_update"
    ERROR_ALERT = "error_alert"
    SYSTEM_ALERT = "system_alert"
    MARKET_ALERT = "market_alert"
    RISK_ALERT = "risk_alert"

@dataclass
class MessageQueueItem:
    message: str
    priority: MessagePriority
    message_type: MessageType
    retry_count: int = 0
    timestamp: float = None
    max_retries: int = 3
    retry_delay: float = 5.0

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()

class TelegramHandler:
    def __init__(self, config: Dict[str, Any]):
        self.token = config.get("token")
        self.chat_id = config.get('chat_id')
        self.base_url = f"https://api.telegram.org/bot{self.token}"
        self.enabled = config.get('enabled', True) and self.token and self.chat_id
        self.timeout = config.get('timeout', 10)
        self.retry_delay = config.get('retry_delay', 5)
        self.max_retries = config.get('max_retries', 3)
        
        # Message queue and rate limiting
        self.message_queue: List[MessageQueueItem] = []
        self.is_processing = False
        self.last_message_time = 0
        self.min_message_interval = config.get('min_message_interval', 1.0)  # seconds
        self.daily_message_limit = config.get('daily_message_limit', 100)
        self.message_count_today = 0
        self.last_reset_time = time.time()
        
        # Message templates
        self.templates = {
            MessageType.TRADE_ALERT: self._format_trade_alert,
            MessageType.PERFORMANCE_UPDATE: self._format_performance_update,
            MessageType.ERROR_ALERT: self._format_error_alert,
            MessageType.SYSTEM_ALERT: self._format_system_alert,
            MessageType.MARKET_ALERT: self._format_market_alert,
            MessageType.RISK_ALERT: self._format_risk_alert
        }
        
        # Initialize HTTP client with connection pooling
        self.client = httpx.AsyncClient(
            timeout=self.timeout,
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
            transport=httpx.AsyncHTTPTransport(retries=2)
        )
        
        logger.info(f"Telegram handler initialized. Enabled: {self.enabled}")

    async def send_message(self, message: str, priority: MessagePriority = MessagePriority.NORMAL, 
                         message_type: MessageType = MessageType.SYSTEM_ALERT) -> bool:
        """
        Send a message with priority handling and rate limiting
        
        Returns:
        bool: True if message was sent or queued successfully
        """
        if not self.enabled:
            logger.debug("Telegram notifications are disabled")
            return False
        
        # Check daily message limit
        self._reset_daily_counter_if_needed()
        if self.message_count_today >= self.daily_message_limit:
            logger.warning("Daily message limit reached")
            return False
        
        # Format message based on type
        formatted_message = self.templates.get(message_type, lambda x: x)(message)
        
        # Create queue item
        queue_item = MessageQueueItem(
            message=formatted_message,
            priority=priority,
            message_type=message_type,
            max_retries=self.max_retries,
            retry_delay=self.retry_delay
        )
        
        # Add to queue based on priority
        self._add_to_queue(queue_item)
        
        # Start processing if not already running
        if not self.is_processing:
            asyncio.create_task(self._process_queue())
        
        return True

    def _add_to_queue(self, item: MessageQueueItem) -> None:
        """Add message to queue with priority ordering"""
        # Insert based on priority (higher priority first)
        for i, existing_item in enumerate(self.message_queue):
            if item.priority.value > existing_item.priority.value:
                self.message_queue.insert(i, item)
                return
        
        self.message_queue.append(item)

    async def _process_queue(self) -> None:
        """Process messages from the queue with rate limiting"""
        if self.is_processing:
            return
            
        self.is_processing = True
        
        try:
            while self.message_queue:
                # Get highest priority message
                item = self.message_queue.pop(0)
                
                # Rate limiting
                current_time = time.time()
                time_since_last = current_time - self.last_message_time
                if time_since_last < self.min_message_interval:
                    await asyncio.sleep(self.min_message_interval - time_since_last)
                
                # Send message
                success = await self._send_message_direct(item.message)
                
                if success:
                    self.last_message_time = time.time()
                    self.message_count_today += 1
                    logger.debug(f"Telegram message sent successfully (Type: {item.message_type.value})")
                else:
                    # Retry logic
                    item.retry_count += 1
                    if item.retry_count < item.max_retries:
                        item.timestamp = time.time() + item.retry_delay * (2 ** item.retry_count)
                        self._add_to_queue(item)
                        logger.warning(f"Message failed, queued for retry {item.retry_count}")
                    else:
                        logger.error(f"Message failed after {item.max_retries} retries: {item.message[:100]}...")
                
                # Small delay between messages
                await asyncio.sleep(0.1)
                
        except Exception as e:
            logger.error(f"Error processing telegram queue: {e}")
        finally:
            self.is_processing = False

    async def _send_message_direct(self, message: str) -> bool:
        """Send message directly to Telegram API"""
        if not self.enabled:
            return False
            
        url = f"{self.base_url}/sendMessage"
        payload = {
            'chat_id': self.chat_id,
            'text': message,
            'parse_mode': 'HTML',
            'disable_web_page_preview': True
        }
        
        try:
            response = await self.client.post(url, json=payload)
            response.raise_for_status()
            return True
            
        except httpx.HTTPStatusError as e:
            logger.error(f"Telegram API error: {e.response.status_code} - {e.response.text}")
            # Don't retry on certain errors
            if e.response.status_code in [400, 403, 404]:
                return True  # Consider it "delivered" to avoid retries
            return False
            
        except (httpx.RequestError, httpx.TimeoutException) as e:
            logger.warning(f"Telegram network error: {e}")
            return False
            
        except Exception as e:
            logger.error(f"Unexpected telegram error: {e}")
            return False

    def _reset_daily_counter_if_needed(self) -> None:
        """Reset daily message counter if it's a new day"""
        current_time = time.time()
        if current_time - self.last_reset_time >= 86400:  # 24 hours
            self.message_count_today = 0
            self.last_reset_time = current_time

    # Message formatting methods
    def _format_trade_alert(self, trade_details: Union[Dict, str]) -> str:
        """Format trade alert message"""
        if isinstance(trade_details, str):
            return trade_details
            
        message = f"""
🚀 <b>TRADE ALERT</b>

<b>Symbol:</b> {trade_details.get('symbol', 'N/A')}
<b>Direction:</b> {trade_details.get('side', 'N/A').upper()}
<b>Entry Price:</b> ${trade_details.get('entry_price', 0):,.2f}
<b>Size:</b> {trade_details.get('amount', 0):.4f}
<b>Leverage:</b> {trade_details.get('leverage', 1)}x
<b>Confidence:</b> {trade_details.get('confidence', 0)*100:.1f}%

<b>Stop Loss:</b> ${trade_details.get('sl_price', 0):,.2f}
<b>Take Profit:</b> ${trade_details.get('tp_price', 0):,.2f}

<b>Strategy:</b> {trade_details.get('strategy', 'N/A')}
<b>Risk Score:</b> {trade_details.get('risk_score', 0):.2f}
"""
        return message.strip()

    def _format_performance_update(self, performance_data: Union[Dict, str]) -> str:
        """Format performance update message"""
        if isinstance(performance_data, str):
            return performance_data
            
        # Determine emoji based on performance
        pnl = performance_data.get('daily_pnl', 0)
        emoji = "📈" if pnl >= 0 else "📉"
        
        message = f"""
{emoji} <b>PERFORMANCE UPDATE</b>

<b>Portfolio Value:</b> ${performance_data.get('portfolio_value', 0):,.2f}
<b>24h PnL:</b> ${pnl:+,.2f} ({performance_data.get('daily_pnl_pct', 0)*100:+.2f}%)
<b>Total PnL:</b> ${performance_data.get('total_pnl', 0):+,.2f}

<b>Win Rate:</b> {performance_data.get('win_rate', 0)*100:.1f}%
<b>Active Trades:</b> {performance_data.get('active_trades', 0)}
<b>Max Drawdown:</b> {performance_data.get('max_drawdown', 0)*100:.1f}%

<b>Sharpe Ratio:</b> {performance_data.get('sharpe_ratio', 0):.2f}
<b>Calmar Ratio:</b> {performance_data.get('calmar_ratio', 0):.2f}
"""
        return message.strip()

    def _format_error_alert(self, error_data: Union[Dict, str]) -> str:
        """Format error alert message"""
        if isinstance(error_data, str):
            return f"❌ <b>ERROR:</b> {error_data}"
            
        message = f"""
❌ <b>ERROR ALERT</b>

<b>Type:</b> {error_data.get('type', 'Unknown')}
<b>Module:</b> {error_data.get('module', 'Unknown')}
<b>Time:</b> {error_data.get('timestamp', datetime.now().isoformat())}

<b>Message:</b>
<code>{error_data.get('message', 'No details')}</code>

<b>Traceback:</b>
<pre>{error_data.get('traceback', 'No traceback')[:1000]}</pre>
"""
        return message.strip()

    def _format_system_alert(self, system_data: Union[Dict, str]) -> str:
        """Format system alert message"""
        if isinstance(system_data, str):
            return f"⚙️ <b>SYSTEM:</b> {system_data}"
            
        message = f"""
⚙️ <b>SYSTEM ALERT</b>

<b>Status:</b> {system_data.get('status', 'Unknown')}
<b>Uptime:</b> {system_data.get('uptime', 'Unknown')}
<b>Memory Usage:</b> {system_data.get('memory_usage', 'Unknown')}%
<b>CPU Usage:</b> {system_data.get('cpu_usage', 'Unknown')}%

<b>Message:</b>
{system_data.get('message', 'No details')}
"""
        return message.strip()

    def _format_market_alert(self, market_data: Union[Dict, str]) -> str:
        """Format market alert message"""
        if isinstance(market_data, str):
            return f"🌐 <b>MARKET:</b> {market_data}"
            
        message = f"""
🌐 <b>MARKET ALERT</b>

<b>Symbol:</b> {market_data.get('symbol', 'N/A')}
<b>Price:</b> ${market_data.get('price', 0):,.2f}
<b>24h Change:</b> {market_data.get('change_24h', 0)*100:+.2f}%
<b>Volume:</b> ${market_data.get('volume', 0):,.0f}

<b>Signal:</b> {market_data.get('signal', 'NEUTRAL')}
<b>Strength:</b> {market_data.get('strength', 0)*100:.1f}%

<b>Message:</b>
{market_data.get('message', 'No details')}
"""
        return message.strip()

    def _format_risk_alert(self, risk_data: Union[Dict, str]) -> str:
        """Format risk alert message"""
        if isinstance(risk_data, str):
            return f"⚠️ <b>RISK:</b> {risk_data}"
            
        message = f"""
⚠️ <b>RISK ALERT</b>

<b>Level:</b> {risk_data.get('level', 'MEDIUM')}
<b>Type:</b> {risk_data.get('type', 'Unknown')}
<b>Symbol:</b> {risk_data.get('symbol', 'ALL')}

<b>Drawdown:</b> {risk_data.get('drawdown', 0)*100:.1f}%
<b>Consecutive Losses:</b> {risk_data.get('consecutive_losses', 0)}
<b>Volatility:</b> {risk_data.get('volatility', 0)*100:.1f}%

<b>Action:</b> {risk_data.get('action', 'MONITOR')}
<b>Message:</b> {risk_data.get('message', 'No details')}
"""
        return message.strip()

    # Convenience methods for common message types
    async def send_trade_alert(self, trade_details: Dict) -> bool:
        """Send trade alert"""
        return await self.send_message(
            trade_details, 
            MessagePriority.HIGH, 
            MessageType.TRADE_ALERT
        )

    async def send_performance_update(self, performance_data: Dict) -> bool:
        """Send performance update"""
        return await self.send_message(
            performance_data, 
            MessagePriority.NORMAL, 
            MessageType.PERFORMANCE_UPDATE
        )

    async def send_error_alert(self, error: Exception, module: str = "Unknown") -> bool:
        """Send error alert"""
        error_data = {
            'type': type(error).__name__,
            'module': module,
            'message': str(error),
            'traceback': traceback.format_exc(),
            'timestamp': datetime.now().isoformat()
        }
        return await self.send_message(
            error_data, 
            MessagePriority.CRITICAL, 
            MessageType.ERROR_ALERT
        )

    async def send_system_alert(self, status: str, message: str, **metrics) -> bool:
        """Send system alert"""
        system_data = {
            'status': status,
            'message': message,
            'timestamp': datetime.now().isoformat(),
            **metrics
        }
        return await self.send_message(
            system_data, 
            MessagePriority.NORMAL, 
            MessageType.SYSTEM_ALERT
        )

    async def send_market_alert(self, symbol: str, signal: str, strength: float, **data) -> bool:
        """Send market alert"""
        market_data = {
            'symbol': symbol,
            'signal': signal,
            'strength': strength,
            'timestamp': datetime.now().isoformat(),
            **data
        }
        return await self.send_message(
            market_data, 
            MessagePriority.NORMAL, 
            MessageType.MARKET_ALERT
        )

    async def send_risk_alert(self, level: str, alert_type: str, message: str, **data) -> bool:
        """Send risk alert"""
        risk_data = {
            'level': level,
            'type': alert_type,
            'message': message,
            'timestamp': datetime.now().isoformat(),
            **data
        }
        return await self.send_message(
            risk_data, 
            MessagePriority.HIGH, 
            MessageType.RISK_ALERT
        )

    async def test_connection(self) -> bool:
        """Test Telegram connection"""
        if not self.enabled:
            return False
            
        try:
            url = f"{self.base_url}/getMe"
            response = await self.client.get(url)
            response.raise_for_status()
            logger.info("Telegram connection test successful")
            return True
        except Exception as e:
            logger.error(f"Telegram connection test failed: {e}")
            return False

    async def close(self) -> None:
        """Cleanup resources"""
        try:
            await self.client.aclose()
            logger.info("Telegram handler closed")
        except Exception as e:
            logger.error(f"Error closing telegram handler: {e}")

    def __del__(self) -> None:
        """Destructor to ensure cleanup"""
        try:
            asyncio.create_task(self.close())
        except:
            pass

# Example usage
async def main():
    # Example configuration
    config = {
        "token": "YOUR_BOT_TOKEN",
        "chat_id": "YOUR_CHAT_ID",
        "enabled": True,
        "timeout": 10,
        "retry_delay": 5,
        "max_retries": 3,
        "min_message_interval": 1.0,
        "daily_message_limit": 100
    }
    
    # Initialize handler
    telegram = TelegramHandler(config)
    
    # Test connection
    await telegram.test_connection()
    
    # Send different types of messages
    trade_details = {
        'symbol': 'BTC/USDT',
        'side': 'long',
        'entry_price': 50000.0,
        'amount': 0.1,
        'leverage': 3,
        'confidence': 0.75,
        'sl_price': 48500.0,
        'tp_price': 52000.0,
        'strategy': 'momentum',
        'risk_score': 0.2
    }
    
    await telegram.send_trade_alert(trade_details)
    
    # Close connection
    await telegram.close()

if __name__ == "__main__":
    asyncio.run(main())