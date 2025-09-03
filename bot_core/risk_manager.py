# risk_manager.py (Enhanced Version)
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import logging
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class RiskManager:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.trade_history: List[Dict] = []
        self.portfolio_history: List[Dict] = []
        self.max_drawdown = 0
        self.current_drawdown = 0
        self.peak_portfolio = 0
        self.consecutive_losses = 0
        self.win_rate = 0
        self.total_trades = 0
        self.winning_trades = 0
        
        # Initialize risk parameters with defaults
        self.risk_params = {
            'max_portfolio_risk': config.get('max_portfolio_risk', 0.02),  # 2% max risk per trade
            'max_daily_loss': config.get('max_daily_loss', 0.05),  # 5% max daily loss
            'max_consecutive_losses': config.get('max_consecutive_losses', 5),
            'max_drawdown_limit': config.get('max_drawdown_limit', 0.15),  # 15% max drawdown
            'volatility_lookback': config.get('volatility_lookback', 20),
            'liquidity_lookback': config.get('liquidity_lookback', 5),
            'position_sizing_method': config.get('position_sizing_method', 'kelly'),  # kelly, fixed, volatility
        }
        
        # Leverage tiers (confidence threshold: leverage)
        self.leverage_tiers = config.get('leverage_tiers', {
            0.8: 3,
            0.7: 2,
            0.6: 1,
            0.5: 1
        })
        
        logger.info("Risk Manager initialized with config: %s", self.risk_params)

    def calculate_dynamic_leverage(self, confidence: float, volatility: float = 1.0) -> int:
        """
        Calculate dynamic leverage based on confidence and market volatility
        
        Parameters:
        confidence: Model confidence score (0-1)
        volatility: Market volatility factor (0-1, higher = more volatile)
        
        Returns:
        int: Leverage multiplier
        """
        # Adjust confidence based on volatility (reduce leverage in high volatility)
        adjusted_confidence = confidence * (1 - volatility * 0.5)
        adjusted_confidence = max(0.1, min(0.95, adjusted_confidence))
        
        leverage = 1  # Default to no leverage
        for threshold, lev in sorted(self.leverage_tiers.items(), reverse=True):
            if adjusted_confidence >= threshold:
                leverage = lev
                break
        
        # Additional volatility-based leverage reduction
        leverage = max(1, int(leverage * (1 - volatility * 0.3)))
        
        logger.debug(f"Leverage calculation: confidence={confidence:.3f}, "
                    f"volatility={volatility:.3f}, leverage={leverage}")
        
        return leverage

    def calculate_position_size(self, portfolio_value: float, confidence: float, 
                              volatility: float = 1.0, liquidity: float = 1.0,
                              symbol: Optional[str] = None) -> Tuple[float, int]:
        """
        Calculate position size with multiple risk factors
        
        Parameters:
        portfolio_value: Total portfolio value
        confidence: Model confidence (0-1)
        volatility: Market volatility factor (0-1)
        liquidity: Market liquidity factor (0-1)
        symbol: Trading symbol (for symbol-specific limits)
        
        Returns:
        tuple: (position_size, leverage)
        """
        # Base risk per trade
        base_risk = portfolio_value * self.risk_params['max_portfolio_risk']
        
        # Adjust for confidence
        confidence_factor = max(0.1, confidence)  # At least 10% of base risk
        size = base_risk * confidence_factor
        
        # Adjust for volatility (reduce size in high volatility)
        volatility_adj = max(0.2, 1 - volatility)  # At least 20% of original size
        size *= volatility_adj
        
        # Adjust for liquidity (reduce size in low liquidity)
        liquidity_adj = max(0.3, liquidity)  # At least 30% of original size
        size *= liquidity_adj
        
        # Apply Kelly criterion if selected
        if self.risk_params['position_sizing_method'] == 'kelly' and self.win_rate > 0:
            kelly_fraction = self._calculate_kelly_fraction()
            size *= kelly_fraction
        
        # Apply drawdown-based size reduction
        drawdown_adj = self._calculate_drawdown_adjustment()
        size *= drawdown_adj
        
        # Apply consecutive losses reduction
        loss_adj = self._calculate_loss_adjustment()
        size *= loss_adj
        
        # Ensure minimum and maximum position sizes
        min_size = portfolio_value * 0.001  # 0.1% minimum
        max_size = portfolio_value * 0.1    # 10% maximum
        size = max(min_size, min(max_size, size))
        
        # Calculate leverage
        leverage = self.calculate_dynamic_leverage(confidence, volatility)
        
        logger.info(f"Position size: ${size:.2f}, Leverage: {leverage}x, "
                   f"Confidence: {confidence:.3f}, Volatility: {volatility:.3f}")
        
        return size, leverage

    def _calculate_kelly_fraction(self) -> float:
        """Calculate Kelly criterion fraction for position sizing"""
        if self.total_trades < 10 or self.win_rate == 0:
            return 0.5  # Default to half Kelly until we have enough data
        
        # Simplified Kelly formula: f = p - (1-p)/b
        # Where p is win rate, b is average win/loss ratio
        win_loss_ratio = self._calculate_win_loss_ratio()
        if win_loss_ratio <= 0:
            return 0.1
        
        kelly_f = self.win_rate - ((1 - self.win_rate) / win_loss_ratio)
        # Use half-Kelly for conservative approach
        return max(0.1, min(0.5, kelly_f * 0.5))

    def _calculate_win_loss_ratio(self) -> float:
        """Calculate average win/loss ratio"""
        if not self.trade_history:
            return 1.0
        
        winning_returns = [t['pnl_pct'] for t in self.trade_history if t['pnl_pct'] > 0]
        losing_returns = [abs(t['pnl_pct']) for t in self.trade_history if t['pnl_pct'] < 0]
        
        if not winning_returns or not losing_returns:
            return 1.0
        
        avg_win = sum(winning_returns) / len(winning_returns)
        avg_loss = sum(losing_returns) / len(losing_returns)
        
        return avg_win / avg_loss if avg_loss > 0 else 10.0  # Cap at 10:1

    def _calculate_drawdown_adjustment(self) -> float:
        """Reduce position size during drawdown periods"""
        if self.current_drawdown > self.risk_params['max_drawdown_limit'] * 0.5:
            # Reduce size by 50% when at half of max drawdown limit
            reduction = 1 - (self.current_drawdown / self.risk_params['max_drawdown_limit'])
            return max(0.3, reduction)
        return 1.0

    def _calculate_loss_adjustment(self) -> float:
        """Reduce position size after consecutive losses"""
        if self.consecutive_losses >= self.risk_params['max_consecutive_losses']:
            reduction = 1 / (self.consecutive_losses + 1)
            return max(0.2, reduction)
        return 1.0

    def calculate_trailing_sl(self, trade: Dict, current_price: float, 
                            volatility: float = 1.0) -> float:
        """
        Calculate dynamic trailing stop loss
        
        Parameters:
        trade: Trade dictionary
        current_price: Current market price
        volatility: Current market volatility (0-1)
        
        Returns:
        float: New stop loss price
        """
        if 'atr' not in trade:
            logger.warning("ATR not found in trade data, using default SL")
            return self._calculate_fixed_stop_loss(trade, current_price)
        
        # Dynamic ATR multiplier based on volatility
        base_multiplier = self.config.get('trailing_sl_atr_multiplier', 2.0)
        atr_multiplier = base_multiplier * (1 + volatility * 0.5)  # Wider SL in high volatility
        
        sl_distance = trade['atr'] * atr_multiplier
        new_sl_price = trade.get('sl_price', 0)
        
        if trade['side'] == 'long':
            # Initial SL is set below entry
            if new_sl_price == 0:
                new_sl_price = trade['entry_price'] - sl_distance
            
            # Trail the stop up
            potential_new_sl = current_price - sl_distance
            if potential_new_sl > new_sl_price:
                new_sl_price = potential_new_sl
                logger.debug(f"Long SL updated: {new_sl_price:.4f}")
        
        elif trade['side'] == 'short':
            # Initial SL is set above entry
            if new_sl_price == 0:
                new_sl_price = trade['entry_price'] + sl_distance
            
            # Trail the stop down
            potential_new_sl = current_price + sl_distance
            if potential_new_sl < new_sl_price:
                new_sl_price = potential_new_sl
                logger.debug(f"Short SL updated: {new_sl_price:.4f}")
        
        return new_sl_price

    def _calculate_fixed_stop_loss(self, trade: Dict, current_price: float) -> float:
        """Fallback fixed percentage stop loss"""
        fixed_sl_pct = self.config.get('fixed_stop_loss_pct', 0.02)  # 2% default
        
        if trade['side'] == 'long':
            return trade['entry_price'] * (1 - fixed_sl_pct)
        else:
            return trade['entry_price'] * (1 + fixed_sl_pct)

    def calculate_take_profit(self, trade: Dict, current_price: float, 
                            confidence: float = 0.5) -> float:
        """
        Calculate dynamic take profit levels
        
        Parameters:
        trade: Trade dictionary
        current_price: Current market price
        confidence: Model confidence
        
        Returns:
        float: Take profit price
        """
        risk_reward_ratio = self.config.get('risk_reward_ratio', 2.0)
        
        # Adjust R/R ratio based on confidence
        adjusted_rr = risk_reward_ratio * (0.8 + confidence * 0.4)  # 0.8-1.2x adjustment
        
        if trade['side'] == 'long':
            risk = trade['entry_price'] - trade.get('sl_price', trade['entry_price'] * 0.98)
            return trade['entry_price'] + risk * adjusted_rr
        else:
            risk = trade.get('sl_price', trade['entry_price'] * 1.02) - trade['entry_price']
            return trade['entry_price'] - risk * adjusted_rr

    def update_trade_history(self, trade: Dict) -> None:
        """Update trade history and performance metrics"""
        self.trade_history.append(trade)
        self.total_trades += 1
        
        if trade['pnl_pct'] > 0:
            self.winning_trades += 1
            self.consecutive_losses = 0
        else:
            self.consecutive_losses += 1
        
        self.win_rate = self.winning_trades / self.total_trades if self.total_trades > 0 else 0
        
        logger.info(f"Trade updated: PnL {trade['pnl_pct']:.2%}, "
                   f"Win rate: {self.win_rate:.2%}, Consecutive losses: {self.consecutive_losses}")

    def update_portfolio_value(self, portfolio_value: float) -> None:
        """Update portfolio value and drawdown calculations"""
        self.portfolio_history.append({
            'timestamp': datetime.now(),
            'value': portfolio_value,
            'drawdown': self.current_drawdown
        })
        
        # Update peak portfolio value
        if portfolio_value > self.peak_portfolio:
            self.peak_portfolio = portfolio_value
            self.current_drawdown = 0
        else:
            self.current_drawdown = (self.peak_portfolio - portfolio_value) / self.peak_portfolio
            self.max_drawdown = max(self.max_drawdown, self.current_drawdown)
        
        # Keep history manageable
        if len(self.portfolio_history) > 1000:
            self.portfolio_history = self.portfolio_history[-1000:]

    def should_stop_trading(self, portfolio_value: float) -> bool:
        """Check if trading should be stopped based on risk rules"""
        # Check daily loss limit
        today_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        today_values = [p for p in self.portfolio_history 
                       if p['timestamp'] >= today_start]
        
        if today_values:
            daily_start = today_values[0]['value']
            daily_loss = (daily_start - portfolio_value) / daily_start
            if daily_loss > self.risk_params['max_daily_loss']:
                logger.warning(f"Daily loss limit exceeded: {daily_loss:.2%}")
                return True
        
        # Check max drawdown
        if self.current_drawdown > self.risk_params['max_drawdown_limit']:
            logger.warning(f"Max drawdown limit exceeded: {self.current_drawdown:.2%}")
            return True
        
        # Check consecutive losses
        if self.consecutive_losses >= self.risk_params['max_consecutive_losses']:
            logger.warning(f"Max consecutive losses reached: {self.consecutive_losses}")
            return True
        
        return False

    def get_risk_metrics(self) -> Dict[str, Any]:
        """Get current risk metrics"""
        return {
            'win_rate': self.win_rate,
            'total_trades': self.total_trades,
            'consecutive_losses': self.consecutive_losses,
            'current_drawdown': self.current_drawdown,
            'max_drawdown': self.max_drawdown,
            'portfolio_value': self.portfolio_history[-1]['value'] if self.portfolio_history else 0,
            'trading_allowed': not self.should_stop_trading(
                self.portfolio_history[-1]['value'] if self.portfolio_history else 0
            )
        }

    def calculate_volatility_factor(self, prices: pd.Series, 
                                  lookback: Optional[int] = None) -> float:
        """
        Calculate volatility factor (0-1) for risk adjustment
        
        Parameters:
        prices: Price series
        lookback: Lookback period (optional)
        
        Returns:
        float: Volatility factor (0 = low, 1 = high)
        """
        lookback = lookback or self.risk_params['volatility_lookback']
        
        if len(prices) < lookback:
            return 0.5  # Default medium volatility
        
        returns = prices.pct_change().dropna()
        if len(returns) < lookback:
            return 0.5
        
        # Calculate rolling volatility
        volatility = returns.rolling(window=lookback).std().iloc[-1]
        
        # Normalize to 0-1 range (assuming typical crypto volatility)
        # You might want to adjust these thresholds based on your market
        normalized_volatility = min(1.0, volatility * np.sqrt(365) / 2.0)  # Annualized volatility capped at 200%
        
        logger.debug(f"Volatility factor: {normalized_volatility:.3f} "
                    f"(raw volatility: {volatility:.6f})")
        
        return normalized_volatility

    def calculate_liquidity_factor(self, order_book: Dict, 
                                 lookback: Optional[int] = None) -> float:
        """
        Calculate liquidity factor (0-1) for risk adjustment
        
        Parameters:
        order_book: Order book data
        lookback: Lookback period for historical comparison (optional)
        
        Returns:
        float: Liquidity factor (0 = low, 1 = high)
        """
        # Simple liquidity estimation based on order book depth
        try:
            bids = order_book.get('bids', [])
            asks = order_book.get('asks', [])
            
            if not bids or not asks:
                return 0.5
            
            # Calculate total depth in top 10 levels
            bid_depth = sum(amount for price, amount in bids[:10])
            ask_depth = sum(amount for price, amount in asks[:10])
            total_depth = bid_depth + ask_depth
            
            # Normalize based on typical values (adjust based on your market)
            # This is a simple heuristic - you might want to improve this
            if total_depth > 1000:  # Example threshold
                liquidity = 1.0
            elif total_depth > 100:
                liquidity = 0.7
            elif total_depth > 10:
                liquidity = 0.4
            else:
                liquidity = 0.1
                
            logger.debug(f"Liquidity factor: {liquidity:.3f} (depth: {total_depth:.2f})")
            return liquidity
            
        except Exception as e:
            logger.warning(f"Error calculating liquidity factor: {e}")
            return 0.5

    def reset_daily_metrics(self) -> None:
        """Reset daily metrics (call this at market open)"""
        self.consecutive_losses = 0
        # Keep other metrics as they are long-term
        logger.info("Daily risk metrics reset")

# Example usage and testing
if __name__ == "__main__":
    # Example configuration
    config = {
        'max_portfolio_risk': 0.02,
        'max_daily_loss': 0.05,
        'max_consecutive_losses': 5,
        'max_drawdown_limit': 0.15,
        'leverage_tiers': {0.8: 3, 0.7: 2, 0.6: 1, 0.5: 1},
        'trailing_sl_atr_multiplier': 2.0,
        'risk_reward_ratio': 2.0
    }
    
    risk_manager = RiskManager(config)
    
    # Test position sizing
    portfolio_value = 10000
    confidence = 0.75
    volatility = 0.3
    liquidity = 0.8
    
    position_size, leverage = risk_manager.calculate_position_size(
        portfolio_value, confidence, volatility, liquidity
    )
    
    print(f"Position Size: ${position_size:.2f}")
    print(f"Leverage: {leverage}x")