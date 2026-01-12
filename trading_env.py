import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

class BitcoinTradingEnv(gym.Env):
    """
    A Custom Trading Environment that follows gymnasium.Env API
    """
    metadata = {'render_modes': ['human']}

    def __init__(self, df, initial_balance=10000, commission=0.001):
        super(BitcoinTradingEnv, self).__init__()

        self.df = df
        self.initial_balance = initial_balance
        self.commission = commission # 0.1% trading fee (realistic)

        # Action Space: 0=Hold, 1=Buy, 2=Sell
        self.action_space = spaces.Discrete(3)

        # Observation Space: [RSI, Daily_Return]
        # We normalize values roughly between -1 and 1 or 0 and 1
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(2,), dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Reset Portfolio
        self.balance = self.initial_balance
        self.btc_held = 0
        self.net_worth = self.initial_balance
        self.current_step = 0
        
        # Starting Step (skip first few rows to calculate returns)
        self.current_step = 1

        return self._next_observation(), {}

    def _next_observation(self):
        # Get the data for the current step
        # Feature 1: RSI (Normalized by dividing by 100)
        rsi = self.df.loc[self.current_step, 'RSI'] / 100.0
        
        # Feature 2: Daily Return (Price Change since yesterday)
        # (Price_Today - Price_Yesterday) / Price_Yesterday
        price_today = self.df.loc[self.current_step, 'Close']
        price_yesterday = self.df.loc[self.current_step - 1, 'Close']
        daily_return = (price_today - price_yesterday) / price_yesterday

        return np.array([rsi, daily_return], dtype=np.float32)

    def step(self, action):
        # 1. Execute Action
        current_price = self.df.loc[self.current_step, 'Close']
        reward = 0
        
        prev_net_worth = self.net_worth

        # Logic: 
        # 0: Hold (Do nothing)
        # 1: Buy (Convert all Cash to BTC)
        # 2: Sell (Convert all BTC to Cash)
        
        if action == 1: # BUY
            if self.balance > 0:
                # Calculate BTC we can buy
                btc_bought = self.balance / current_price
                # Apply Commission
                cost = btc_bought * current_price * self.commission
                self.btc_held = btc_bought
                self.balance -= (btc_bought * current_price + cost) # Deduct cost
        
        elif action == 2: # SELL
            if self.btc_held > 0:
                # Convert BTC to Cash
                sales_val = self.btc_held * current_price
                cost = sales_val * self.commission
                self.balance += (sales_val - cost)
                self.btc_held = 0

        # 2. Update Net Worth
        # Net Worth = Cash + (BTC * Current Price)
        self.net_worth = self.balance + (self.btc_held * current_price)

        # 3. Calculate Reward
        # Reward is the CHANGE in Net Worth (Did we make money this step?)
        reward = self.net_worth - prev_net_worth
        
        # 4. Advance Time
        self.current_step += 1
        terminated = self.current_step >= len(self.df) - 1
        truncated = False

        obs = self._next_observation()
        info = {'net_worth': self.net_worth}

        return obs, reward, terminated, truncated, info

    def render(self, mode='human'):
        print(f"Step: {self.current_step}, Net Worth: {self.net_worth:.2f}")