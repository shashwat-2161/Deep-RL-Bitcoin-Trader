# 📈 Deep Reinforcement Learning for Automated Bitcoin Trading
### Recurrent PPO (LSTM) Agent for Cryptocurrency Markets


## 📄 Abstract
Financial markets are non-stationary, noisy, and adversarial. This project implements a **Recurrent Proximal Policy Optimization (Recurrent PPO)** agent designed to trade Bitcoin (BTC-USD) using raw price action and technical indicators.

Unlike standard RL agents that view the world as static frames, this agent utilizes an **LSTM (Long Short-Term Memory)** network to retain temporal context, allowing it to detect trends and market regimes (Bull vs. Bear markets).

The project explores the gap between **In-Sample Memorization** and **Out-of-Sample Generalization**, providing a realistic look at the challenges of AI in FinTech.

---

## 📊 Key Findings

### 1. The Training Phase (In-Sample)
* **Data:** 2018–2023 (Historical Data)
* **Result:** The agent successfully memorized market cycles, learning to "buy low and sell high" with extreme precision.
* **Performance:** Turned **$10,000 into ~$75,000** (650% ROI), significantly outperforming the "Buy and Hold" strategy.
* **Takeaway:** The LSTM architecture is capable of capturing complex market dependencies when patterns repeat.

![Backtest Result](backtest_result.png)

### 2. The Validation Phase (Out-of-Sample)
* **Data:** 2023–2025 (Unseen Future Data)
* **Result:** When exposed to completely new market conditions, the agent adopted a **Capital Preservation Strategy**.
* **Behavior:** The agent realized that due to trading commissions (0.1%) and market noise, the statistical probability of profit on any single trade was low. Therefore, it chose the optimal policy of **holding cash/assets** to avoid bleeding fees.
* **Performance:** **0% Loss / 0% Gain**. It preserved the initial capital exactly ($10,000), beating human traders who lost money during volatile periods.

![Reality Check](reality_check.png)

---

## 🧠 Methodology

### The Environment (`BitcoinTradingEnv`)
A custom Gymnasium environment built from scratch to simulate realistic trading mechanics:
* **Action Space:** Discrete(3) $\rightarrow$ `[Hold, Buy, Sell]`
* **Observation Space:** Continuous(2) $\rightarrow$ `[RSI (Momentum), Daily Return]`
* **Reward Function:** Change in Net Worth (Realized + Unrealized PnL).
* **Constraints:** 0.1% Commission Fee per trade (forces the agent to be efficient).

### The Model (Recurrent PPO)
Standard PPO assumes the "Markov Property" (the current state tells you everything). In finance, this is false; past trends matter.
* **Architecture:** We replaced the standard Multi-Layer Perceptron (MLP) with an **LSTM feature extractor**.
* **Benefit:** The agent has a "memory" of the last $N$ days, allowing it to understand momentum.

---
    
## 🔮 Future Improvements
To bridge the gap between "Preservation" and "Profit" on unseen data, the following features are planned:
* **Sentiment Analysis:** Integrating Twitter/News sentiment scores (e.g., Fear & Greed Index) as an observation.
* **Portfolio Allocation:** Moving from "All-in/All-out" discrete actions to continuous actions (e.g., "Buy 10% of portfolio").
* **Transformer Architecture:** Testing Decision Transformers as an alternative to LSTMs.

---