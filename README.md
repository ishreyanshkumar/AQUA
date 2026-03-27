# Aqua

1. **DAILY** stock selection (cross-sectional factor model)
2. **INTRADAY** reinforcement learning execution (PPO)
3. **PORTFOLIO**-level backtesting

The system is designed for:
- Research-grade backtesting
- Competitions
- Serious quantitative experimentation

---

## Table of Contents
1. [High-Level Architecture](#1-high-level-architecture)
2. [Project Folder Structure](#2-project-folder-structure)
3. [Data Requirements (CSV format)](#3-data-requirements-csv-format)
4. [Intraday RL Engine (RL.py)](#4-intraday-rl-engine-rlpy)
5. [Daily Stock Selection (StockSelection.py)](#5-daily-stock-selection-stockselectionpy)
6. [Portfolio Testing](#6-portfolio-testing)
7. [Commands & Usage](#7-commands--usage)
8. [Configuration](#8-configuration)
9. [Output Files & Metrics](#9-output-files--metrics)
10. [Lookahead-Free Guarantees](#10-lookahead-free-guarantees)
11. [Troubleshooting](#11-troubleshooting)
12. [Recommended Workflow](#12-recommended-workflow)

---

## 1. High-Level Architecture

```mermaid
graph TD
    subgraph DataSource [Data Source]
        yfinance[yfinance API]
        CSV[Local CSV Data]
    end

    subgraph SelectionProcess [Daily Stock Selection]
        SS[StockSelection.py]
        Factors[Factors: Momentum, Volatility, Liquidity, Beta]
        Map[selection_map.json]
    end

    subgraph RLEngine [Intraday RL Engine]
        RL[RL.py]
        HMM[HMM Regime Detector]
        XGB[XGBoost Regime Detector]
        PPO[PPO Trading Agent]
    end

    subgraph Backtesting [Portfolio Performance]
        BT[Portfolio Backtest]
        PnL[Aggregated PnL & Metrics]
    end

    yfinance --> SS
    CSV --> RL
    SS --> Factors
    Factors --> Map
    Map --> RL
    RL --> HMM
    RL --> XGB
    HMM --> PPO
    XGB --> PPO
    PPO --> BT
    BT --> PnL

    style SS fill:#f9f,stroke:#333
    style RL fill:#bbf,stroke:#333
    style Map fill:#fff,stroke:#333
```

---

## 2. Project Folder Structure

```text
project_folder/
├── RL.py                         # Main RL engine
├── StockSelection.py             # Daily stock selection
├── README.md                     # THIS FILE
├── selection_map.json            # Generated daily selections
│
├── data/                         # RAW DATA
│   ├── SWIGGY_minute.csv
│   ├── RELIANCE_minute.csv
│   ├── ABB_NS.csv
│   ├── HDFCBANK_NS.csv
│   └── MARKET_NSEI.csv
│
├── SWIGGY_2min/                  # Auto-generated intraday days
│   ├── day0.csv
│   ├── day1.csv
│   └── ...
│
├── Models_SWIGGY/                # Saved models
│   ├── ppo_trading_model_SWIGGY.zip
│   ├── ppo_trading_model_SWIGGY_vecnormalize.pkl
│   ├── regime_detector_model.pkl
│   └── hmm_model.pkl
│
├── signals_SWIGGY/               # BUY / SELL / EXIT signals
├── test_trade_plots/             # Intraday charts
├── test_results/                 # Performance reports
└── portfolio_test_results/       # Portfolio equity & metrics
```

---

## 3. Data Requirements (CSV Format)

### INTRADAY DATA (for RL.py):

**Filename:** `TICKER_minute.csv`
**Example:** `SWIGGY_minute.csv`

**Required columns (case-insensitive):**
- Time / Date / Datetime
- Open
- High
- Low
- Close
- Volume (MANDATORY)

**Example row:**
```text
2024-01-15 09:15:00,550.25,551.00,549.50,550.75,125000
```

### DAILY DATA (for StockSelection.py):
Automatically downloaded via `yfinance` and cached in `data/`.

---

## 4. Intraday RL Engine (RL.py)

**Core features:**
- PPO (Stable-Baselines3)
- Close-to-close execution
- Regime detection using:
    - Hidden Markov Models (HMM)
    - XGBoost classifier

### EXECUTION MODEL:

**Step t:**
- Agent sees indicators computed from `Close[t-1]` and earlier
- Agent chooses action
- Trade executes at `Close[t]`

**Step t+1:**
- Stop-loss / trailing-stop evaluated at `Close[t+1]`

No intrabar assumptions. No future access.

---

## 5. Daily Stock Selection (StockSelection.py)

**Purpose:**
- Select top-K stocks EACH DAY from a large universe
- Provide inputs for portfolio-level RL trading

**Factors used:**
- Long momentum (60-day)
- Medium momentum (20-day)
- Volatility
- Liquidity
- NATR
- Beta vs NSE Index

**Method:**
- Cross-sectional z-scoring PER DAY
- Weighted composite score
- Top-K ranking (default K = 10)

**Output:** `selection_map.json`

**Format:**
```json
{
  "2024-01-11": ["HDFC", "ICICIBANK", "RELIANCE"],
  "2024-01-12": ["TCS", "INFY", "LT"]
}
```

> [!IMPORTANT]
> Selection for day D+1 uses ONLY information from day D.

---

## 6. Portfolio Testing

**Command:**
```bash
python RL.py portfolio_test
```

**What happens:**
- Reads `selection_map.json`
- For each day:
    - Loads selected stocks
    - Runs each stock’s RL agent independently
    - Allocates capital using inverse-volatility weighting
- Aggregates daily portfolio PnL

This simulates a REALISTIC multi-asset trading desk.

---

## 7. Commands & Usage

**Train ONE stock:**
```bash
python RL.py train SWIGGY
```

**Train ALL stocks:**
```bash
python RL.py train_all
```

**Test ONE stock:**
```bash
python RL.py test SWIGGY
```

**Verify NO lookahead:**
```bash
python RL.py verify SWIGGY
```

**Run DAILY stock selection:**
```bash
python StockSelection.py
```

**Run PORTFOLIO backtest:**
```bash
python RL.py portfolio_test
```

---

## 8. Configuration (RL.py → PARAMS)

```python
PARAMS = {
  'WARMUP_MINUTES': 30,
  'TRANSACTION_COST': 0.0005,
  'WINDOW_SIZE': 10,
  'STOP_LOSS_TR': -0.0005,
  'TRAIL_PCT_TR': 0.0005,
  'STOP_LOSS_TE': -0.0004,
  'TRAIL_PCT_TE': 0.0004,
  'NUM_PROCS': 8,
  'EPISODES': 1_000_000,
  'CANDLE_FREQUENCY': '2min',
  'SEED': 2
}
```

---

## 9. Output Metrics

**Example:**
```text
FINAL SUMMARY - SWIGGY
---------------------
Total Days: 150
Initial Capital: $100,000
Final Equity: $125,432
Total PnL: $25,432
CAGR: 42.3%
Sharpe: 1.85
Max Drawdown: 8.2%
Calmar: 5.15
```

---

## 10. Lookahead-Free Guarantees

This system is **MATHEMATICALLY LOOKAHEAD-FREE**:
1. All indicators are computed then shifted by 1 bar
2. Decisions at $t$ only see data $\le t-1$
3. Close-to-close execution
4. Chronological train/test split
5. `VecNormalize` stats frozen during testing
6. Regime models trained strictly on past data
7. Explicit verification via:
   ```bash
   python RL.py verify TICKER
   ```

---

## 11. Troubleshooting

**No data found:**
- Check `TICKER_minute.csv` exists

**Volume missing:**
- Volume column is mandatory

**Slow training:**
- Reduce `EPISODES`
- Check CUDA availability

---

## 12. Recommended Workflow

1. Place intraday CSVs in project folder
2. Run daily stock selection:
   ```bash
   python StockSelection.py
   ```
3. Train all RL models:
   ```bash
   python RL.py train_all
   ```
4. Verify lookahead safety:
   ```bash
   python RL.py verify TICKER
   ```
5. Run portfolio backtest:
   ```bash
   python RL.py portfolio_test
   ```

---
*END OF README*
