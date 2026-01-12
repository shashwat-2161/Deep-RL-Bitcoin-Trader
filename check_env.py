import pandas as pd
from trading_env import BitcoinTradingEnv
from gymnasium.utils.env_checker import check_env

# 1. Load Data
df = pd.read_csv("btc_data_processed.csv")

# 2. Instantiate Environment
env = BitcoinTradingEnv(df)

# 3. Check Compliance
print("Checking Gymnasium compatibility...")
check_env(env)
print("✅ Environment Check Passed! Ready for training.")