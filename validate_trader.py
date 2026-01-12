import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from trading_env import BitcoinTradingEnv
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

# 1. Load Data
df = pd.read_csv("btc_data_processed.csv")

# 2. Strict Split
# Let's say the dataset has 2,500 days.
# Train on first 80% (2000 days). Test on last 20% (500 days).
split_idx = int(len(df) * 0.8)

train_df = df.iloc[:split_idx].reset_index(drop=True)
test_df = df.iloc[split_idx:].reset_index(drop=True)

print(f"Training on {len(train_df)} days. Testing on {len(test_df)} days.")

# 3. Train a NEW Model strictly on Training Data
# We cannot use the old model because it has seen the test data!
train_env = DummyVecEnv([lambda: Monitor(BitcoinTradingEnv(train_df))])

model = RecurrentPPO(
    "MlpLstmPolicy", 
    train_env, 
    verbose=1,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=128,
    device="cuda"
)

print("--- Training on Past Data (2018-2022) ---")
model.learn(total_timesteps=300000) # Shorter training for speed
print("--- Training Complete ---")

# 4. Test on Unseen Future Data (2023-2025)
test_env = DummyVecEnv([lambda: Monitor(BitcoinTradingEnv(test_df))])

obs = test_env.reset()
done = False
net_worths = []

print("--- Testing on Future Data (2023+) ---")
while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, rewards, done, info = test_env.step(action)
    net_worths.append(info[0]['net_worth'])

# 5. Plot the Truth
plt.figure(figsize=(10, 6))
plt.plot(net_worths, label='AI Agent (Unseen Data)', color='blue')
plt.axhline(y=10000, color='r', linestyle='--', label='Initial Investment')
plt.title("The Reality Check: Out-of-Sample Performance")
plt.xlabel("Days (2023-2025)")
plt.ylabel("Net Worth ($)")
plt.legend()
plt.grid()
plt.savefig("reality_check.png")
plt.show()