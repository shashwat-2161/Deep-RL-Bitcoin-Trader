import pandas as pd
import matplotlib.pyplot as plt
import gymnasium as gym
from trading_env import BitcoinTradingEnv
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

# 1. Load Data
df = pd.read_csv("btc_data_processed.csv")

# 2. Create Evaluation Environment
# We use the same environment but we will track every step
env = DummyVecEnv([lambda: Monitor(BitcoinTradingEnv(df))])

# 3. Load Trained Model
model = RecurrentPPO.load("bitcoin_trader_lstm_gpu", env=env)

# 4. Run Simulation
print("--- Starting Backtest ---")
obs = env.reset()
done = False
net_worths = []

while not done:
    # Deterministic=True ensures the AI plays its "Best Move" every time
    action, _states = model.predict(obs, deterministic=True)
    obs, rewards, done, info = env.step(action)
    
    # Extract Net Worth from the info dict (vec_env wraps info in a list)
    net_worth = info[0]['net_worth']
    net_worths.append(net_worth)

print("--- Backtest Complete ---")

# 5. Plot Results
plt.figure(figsize=(10, 6))
plt.plot(net_worths, label='AI Agent')
plt.axhline(y=10000, color='r', linestyle='--', label='Initial Investment ($10k)')
plt.title("AI Trader vs. Market")
plt.xlabel("Days")
plt.ylabel("Net Worth ($)")
plt.legend()
plt.grid()
plt.savefig("backtest_result.png")
plt.show()