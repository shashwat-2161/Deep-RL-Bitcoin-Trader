import pandas as pd
import torch
from trading_env import BitcoinTradingEnv
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor  # <--- REQUIRED for logging
import os

# --- GPU CHECK ---
if torch.cuda.is_available():
    print(f"✅ GPU Detected: {torch.cuda.get_device_name(0)}")
    device_target = "cuda"
else:
    print("⚠️ GPU NOT DETECTED! Training will be slow on CPU.")
    device_target = "cpu"

# 1. Configuration
LOG_DIR = "./trader_tensorboard/"
MODEL_DIR = "./trader_models/"
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# 2. Load Data
df = pd.read_csv("btc_data_processed.csv")

# 3. Create Environment with Monitor Wrapper
# The Monitor wrapper tracks 'episode_reward' and writes it to the logs
env = DummyVecEnv([lambda: Monitor(BitcoinTradingEnv(df))])

# 4. Define the Recurrent Model (GPU Enabled)
model = RecurrentPPO(
    "MlpLstmPolicy", 
    env, 
    verbose=1,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=128,
    gamma=0.99,
    gae_lambda=0.95,
    device=device_target,  # <--- FORCE GPU HERE
    tensorboard_log=LOG_DIR
)

# 5. Train
print(f"--- Starting Crypto Trading Bot Training on {device_target.upper()} ---")
model.learn(total_timesteps=500000, tb_log_name="lstm_trader_gpu_run")
print("--- Training Complete ---")

# 6. Save
model.save("bitcoin_trader_lstm_gpu")
print("Model saved as 'bitcoin_trader_lstm_gpu.zip'")