import numpy as np
import pandas as pd
import warnings
from pathlib import Path
from pykalman import KalmanFilter
from tqdm import tqdm
warnings.filterwarnings('ignore')

START_DAY = 0
END_DAY = 509

INPUT_DIR = 'EBX'
OUTPUT_DIR = 'TrainData'
Path(OUTPUT_DIR).mkdir(exist_ok=True)

INDICATOR_LOOKBACKS = [3, 5, 10, 20]
CHOP_PERIOD = 14
KAMA_PERIOD = 20
KAMA_FAST = 2
KAMA_SLOW = 20
AROON_PERIOD = 20
HA_ITERATIONS = 10
HA_CANDLE_SECONDS = 300
SLOPE_PERIOD = 5
SLOPE_STD_MULT = 1.0
KF_Q = 0.000001
KF_R = 1.0

def load_data(day_number):
    filepath = f"{INPUT_DIR}/day{day_number}.csv"
    df = pd.read_csv(filepath, parse_dates=['Time'])
    df.rename(columns={'Time': 'Timestamp'}, inplace=True)
    df.set_index('Timestamp', inplace=True)
    return df[['Price']].copy()

def resample_to_candles(df, seconds):
    ohlc = df['Price'].resample(f'{seconds}s').ohlc()
    ohlc.columns = ['Open', 'High', 'Low', 'Close']
    return ohlc.dropna()

def calculate_heikin_ashi(df):
    ha = df.copy()
    ha['Close'] = (df['Open'] + df['High'] + df['Low'] + df['Close']) / 4
    ha_opens = [df['Open'].iloc[0]]
    ha_closes = ha['Close'].values
    for i in range(len(df) - 1):
        ha_opens.append((ha_opens[i] + ha_closes[i]) / 2)
    ha['Open'] = ha_opens
    ha['High'] = df[['High']].join(ha[['Open', 'Close']]).max(axis=1)
    ha['Low'] = df[['Low']].join(ha[['Open', 'Close']]).min(axis=1)
    return ha

def apply_ha_iterations(df, iterations):
    result = df.copy()
    for _ in range(iterations):
        result = calculate_heikin_ashi(result)
    return result

def sma(price, window):
    return price.rolling(window=window).mean()

def ema(price, window):
    return price.ewm(span=window, adjust=False).mean()

def wma(price, window):
    weights = np.arange(1, window + 1)
    return price.rolling(window).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)

def dema(price, window):
    ema1 = ema(price, window)
    ema2 = ema(ema1, window)
    return 2 * ema1 - ema2

def tema(price, window):
    ema1 = ema(price, window)
    ema2 = ema(ema1, window)
    ema3 = ema(ema2, window)
    return 3 * ema1 - 3 * ema2 + ema3

def momentum(price, window):
    return price - price.shift(window)

def rsi(price, window):
    delta = price.diff()
    gain = delta.where(delta > 0, 0).rolling(window).mean()
    loss = -delta.where(delta < 0, 0).rolling(window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def stochastic(price, window):
    low_min = price.rolling(window=window).min()
    high_max = price.rolling(window=window).max()
    return 100 * (price - low_min) / (high_max - low_min)

def cci(price, window):
    tp = price
    sma_tp = tp.rolling(window=window).mean()
    mad = tp.rolling(window=window).apply(lambda x: np.abs(x - x.mean()).mean())
    return (tp - sma_tp) / (0.015 * mad)

def cmo(price, window):
    delta = price.diff()
    gain = delta.where(delta > 0, 0).rolling(window).sum()
    loss = -delta.where(delta < 0, 0).rolling(window).sum()
    return 100 * (gain - loss) / (gain + loss)

def zscore(price, window):
    mean = price.rolling(window=window).mean()
    std = price.rolling(window=window).std()
    return (price - mean) / std

def bollinger_bands(price, window, num_std=2):
    mid = sma(price, window)
    std = price.rolling(window=window).std()
    upper = mid + (std * num_std)
    lower = mid - (std * num_std)
    width = (upper - lower) / mid
    return upper, mid, lower, width

def donchian_channels(price, window):
    upper = price.rolling(window=window).max()
    lower = price.rolling(window=window).min()
    mid = (upper + lower) / 2
    return upper, mid, lower

def keltner_channels(price, window, multiplier=2):
    mid = ema(price, window)
    atr_val = atr_simple(price, window)
    upper = mid + (multiplier * atr_val)
    lower = mid - (multiplier * atr_val)
    return upper, mid, lower

def atr_simple(price, window):
    high_low = price.rolling(2).max() - price.rolling(2).min()
    return high_low.rolling(window=window).mean()

def standard_deviation(price, window):
    return price.rolling(window=window).std()

def historical_volatility(price, window):
    returns = np.log(price / price.shift(1))
    return returns.rolling(window=window).std() * np.sqrt(252)

def parkinson_volatility(price, window):
    hl = np.log(price.rolling(2).max() / price.rolling(2).min())
    return hl.rolling(window=window).std() * np.sqrt(252 / (4 * np.log(2)))

def macd(price, fast=12, slow=26, signal=9):
    ema_fast = ema(price, fast)
    ema_slow = ema(price, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram

def calculate_chop(df, period=14):
    df = df.copy()
    df['prev_close'] = df['Close'].shift(1)
    df['TR'] = df[['High', 'Low']].apply(
        lambda x: max(x['High'] - x['Low'], 
                     abs(x['High'] - df.loc[x.name, 'prev_close']) if pd.notna(df.loc[x.name, 'prev_close']) else 0,
                     abs(x['Low'] - df.loc[x.name, 'prev_close']) if pd.notna(df.loc[x.name, 'prev_close']) else 0),
        axis=1
    )
    sum_tr = df['TR'].rolling(window=period).sum()
    max_high = df['High'].rolling(window=period).max()
    min_low = df['Low'].rolling(window=period).min()
    range_hl = max_high - min_low
    chop = 100 * np.log10(sum_tr / (range_hl + 1e-9)) / np.log10(period)
    return chop

def calculate_kama(series, period=20, fast=2, slow=20):
    change = abs(series - series.shift(period))
    volatility = abs(series - series.shift(1)).rolling(window=period).sum()
    er = change / volatility.replace(0, 0.0001)
    fast_sc = 2 / (fast + 1)
    slow_sc = 2 / (slow + 1)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
    kama = np.zeros_like(series)
    kama[:] = np.nan
    start_idx = period
    kama[start_idx-1] = series.iloc[start_idx-1]
    price_values = series.values
    sc_values = sc.values
    for i in range(start_idx, len(series)):
        if np.isnan(sc_values[i]):
            kama[i] = price_values[i]
        else:
            kama[i] = kama[i-1] + sc_values[i] * (price_values[i] - kama[i-1])
    return pd.Series(kama, index=series.index), er

def calculate_aroon(df, window=20):
    arg_max = df['High'].rolling(window=window).apply(lambda x: x.argmax(), raw=True)
    days_since_high = (window - 1) - arg_max
    arg_min = df['Low'].rolling(window=window).apply(lambda x: x.argmin(), raw=True)
    days_since_low = (window - 1) - arg_min
    aroon_up = ((window - days_since_high) / window) * 100
    aroon_down = ((window - days_since_low) / window) * 100
    return aroon_up, aroon_down

def calculate_johnny_ribbon(price, ma_periods, ref_period=100, use_ema=True):
    ref_ma = ema(price, ref_period) if use_ema else sma(price, ref_period)
    ribbon_data = {}
    for period in ma_periods:
        ma = ema(price, period) if use_ema else sma(price, period)
        diff = ma.diff()
        cond_lime = (diff >= 0) & (ma > ref_ma)
        cond_maroon = (diff < 0) & (ma > ref_ma)
        cond_rubi = (diff <= 0) & (ma < ref_ma)
        cond_green = (diff >= 0) & (ma < ref_ma)
        regime = np.select([cond_lime, cond_maroon, cond_rubi, cond_green], [1, 2, 3, 4], default=0)
        ribbon_data[period] = {'ma': ma, 'regime': regime}
    return ribbon_data, ref_ma

def add_time_features(df):
    t = pd.to_datetime(df.index)
    df['H_sin'] = np.sin(2 * np.pi * t.hour / 24)
    df['H_cos'] = np.cos(2 * np.pi * t.hour / 24)
    df['M_sin'] = np.sin(2 * np.pi * t.minute / 60)
    df['M_cos'] = np.cos(2 * np.pi * t.minute / 60)
    return df[['H_sin', 'H_cos', 'M_sin', 'M_cos']]

def calculate_all_features(df_tick):
    features = {}
    df_60s = resample_to_candles(df_tick, 60)
    df_300s = resample_to_candles(df_tick, 300)
    features['candles_60s'] = df_60s
    features['candles_120s'] = df_300s
    price_60s = df_60s['Close']
    
    for period in INDICATOR_LOOKBACKS:
        features[f'momentum_{period}'] = momentum(price_60s, period)
        features[f'rsi_{period}'] = rsi(price_60s, period)
        features[f'stochastic_{period}'] = stochastic(price_60s, period)
        features[f'cci_{period}'] = cci(price_60s, period)
        features[f'cmo_{period}'] = cmo(price_60s, period)

        features[f'atr_{period}'] = atr_simple(price_60s, period)
        features[f'std_{period}'] = standard_deviation(price_60s, period)
        macd_line, signal_line, histogram = macd(price_60s, max(2, period//2), period, max(3, period//3))
        features[f'macd_line_{period}'] = macd_line
        features[f'macd_signal_{period}'] = signal_line
        features[f'macd_hist_{period}'] = histogram
    
    features[f'chop_{CHOP_PERIOD}'] = calculate_chop(df_60s, CHOP_PERIOD)
    features['chop_binary'] = (features[f'chop_{CHOP_PERIOD}'] < 43.2).astype(int)
    kama_val, er_val = calculate_kama(price_60s, KAMA_PERIOD, KAMA_FAST, KAMA_SLOW)
    features[f'kama_{KAMA_PERIOD}'] = kama_val
    features[f'er_{KAMA_PERIOD}'] = er_val
    features['er_binary'] = (er_val > 0.3).astype(int)
    aroon_up, aroon_down = calculate_aroon(df_60s, AROON_PERIOD)
    features[f'aroon_up_{AROON_PERIOD}'] = aroon_up
    features[f'aroon_down_{AROON_PERIOD}'] = aroon_down
    
    df_ha = apply_ha_iterations(df_300s, HA_ITERATIONS)
    features['ha_trend'] = (df_ha['Close'] >= df_ha['Open']).astype(int)
    features['ha_candle_width'] = df_ha['Close'] - df_ha['Open']
    features['ha_body_size'] = abs(df_ha['Close'] - df_ha['Open'])
    features['ha_upper_wick'] = df_ha['High'] - df_ha[['Open', 'Close']].max(axis=1)
    features['ha_lower_wick'] = df_ha[['Open', 'Close']].min(axis=1) - df_ha['Low']
    features['ha_open'] = df_ha['Open']
    features['ha_high'] = df_ha['High']
    features['ha_low'] = df_ha['Low']
    features['ha_close'] = df_ha['Close']
    features['ha_candles'] = df_ha
    
    ma_periods = [2, 3, 5, 8, 12, 15, 18]
    ribbon_data, ref_ma = calculate_johnny_ribbon(df_ha['Close'], ma_periods, 100, True)
    for period, data in ribbon_data.items():
        sampled_ma = data['ma'].resample('60s').last()
        sampled_regime = pd.Series(data['regime'], index=data['ma'].index).resample('60s').last()
        features[f'ribbon_ma_{period}'] = sampled_ma
        features[f'ribbon_regime_{period}'] = sampled_regime
    features['ribbon_ref_ma_100'] = ref_ma.resample('60s').last()
    
    df_60s_with_time = add_time_features(df_60s.copy())
    # features['H_sin'] = df_60s_with_time['H_sin']
    # features['H_cos'] = df_60s_with_time['H_cos']
    # features['M_sin'] = df_60s_with_time['M_sin']
    # features['M_cos'] = df_60s_with_time['M_cos']
    
    feature_df = pd.DataFrame(index=df_60s.index)
    for key, value in features.items():
        if isinstance(value, pd.Series):
            feature_df[key] = value
        elif isinstance(value, pd.DataFrame) and key == 'candles_60s':
            for col in value.columns:
                feature_df[f'candle_{col.lower()}'] = value[col]
    
    return features, feature_df

def generate_kalman_labels(df_tick):
    df = df_tick.copy()
    kf = KalmanFilter(
        transition_matrices=[[1]],
        observation_matrices=[[1]],
        transition_covariance=[[KF_Q]],
        observation_covariance=[[KF_R]],
        initial_state_mean=df['Price'].iloc[0],
        initial_state_covariance=[[1.0]]
    )
    states, _ = kf.smooth(df['Price'].values)
    df['KP'] = states.flatten()
    df['Slope'] = df['KP'].diff(SLOPE_PERIOD)
    df['StdS'] = df['Slope'].rolling(250).std()
    df['UpTh'] = df['StdS'] * SLOPE_STD_MULT
    df['DnTh'] = df['StdS'] * -SLOPE_STD_MULT
    
    pos = pd.Series(0, index=df.index, dtype=int)
    curr_pos = 0
    for i in range(1, len(df)):
        s = df['Slope'].iloc[i]
        up = df['UpTh'].iloc[i]
        dn = df['DnTh'].iloc[i]
        if curr_pos == 1 and s <= 0:
            curr_pos = 0
        elif curr_pos == -1 and s >= 0:
            curr_pos = 0
        if curr_pos == 0:
            if not pd.isna(up) and s > up:
                curr_pos = 1
            elif not pd.isna(dn) and s < dn:
                curr_pos = -1
        pos.iloc[i] = curr_pos
    df['Position'] = pos
    
    prev = df['Position'].shift(1).fillna(0)
    curr = df['Position']
    df['BuyL'] = ((curr == 1) & (prev == 0)).astype(int)
    df['ExitL'] = ((curr == 0) & (prev == 1)).astype(int)
    df['BuyS'] = ((curr == -1) & (prev == 0)).astype(int)
    df['ExitS'] = ((curr == 0) & (prev == -1)).astype(int)
    
    trades = []
    entry_idx = None
    entry_pos = None
    for i in range(len(df)):
        if df['BuyL'].iloc[i] == 1:
            entry_idx = i
            entry_pos = 1
        elif df['BuyS'].iloc[i] == 1:
            entry_idx = i
            entry_pos = -1
        if entry_idx is not None:
            if (entry_pos == 1 and df['ExitL'].iloc[i] == 1) or (entry_pos == -1 and df['ExitS'].iloc[i] == 1):
                entry_price = df['Price'].iloc[entry_idx]
                exit_price = df['Price'].iloc[i]
                if entry_pos == 1:
                    raw_return = (exit_price - entry_price) / entry_price
                else:
                    raw_return = (entry_price - exit_price) / entry_price
                trades.append({
                    'entry_idx': entry_idx,
                    'exit_idx': i,
                    'position': entry_pos,
                    'raw_return': raw_return,
                })
                entry_idx = None
                entry_pos = None
    return df, trades

def label_candles(df_300s, df_seconds, trades):
    labels = pd.Series(0, index=df_300s.index)
    sec_to_candle = {}
    for idx, ts in enumerate(df_300s.index):
        start_sec = idx * HA_CANDLE_SECONDS
        end_sec = (idx + 1) * HA_CANDLE_SECONDS
        for s in range(start_sec, end_sec):
            if s < len(df_seconds):
                sec_to_candle[s] = ts
    
    for trade in trades:
        entry_sec = trade['entry_idx']
        exit_sec = trade['exit_idx']
        if trade['position'] == 1:
            label = 0
        else:
            label = 1
        for s in range(entry_sec, exit_sec + 1):
            if s in sec_to_candle:
                candle_ts = sec_to_candle[s]
                labels[candle_ts] = label
    return labels+


def create_training_data(day_number, is_first_day=False):
    df_tick = load_data(day_number)
    features, feature_df = calculate_all_features(df_tick)
    df_seconds, trades = generate_kalman_labels(df_tick)
    df_300s = features['candles_120s']
    labels = label_candles(df_300s, df_seconds, trades)
    
    start_time = feature_df.index[0]
    cutoff_30min = start_time + pd.Timedelta(minutes=30)
    early_data = feature_df[feature_df.index <= cutoff_30min]
    
    early_stats = {}
    for col in feature_df.columns:
        early_stats[col] = early_data[col].notna().sum()
    
    train_timestamps_120s = [ts for ts in df_300s.index if ts >= cutoff_30min]
    
    X_data = []
    for target_ts in train_timestamps_120s:
        row_features = {}
        current_time = {}
        for feature_name in feature_df.columns:
            if feature_name in ['H_sin', 'H_cos', 'M_sin', 'M_cos']:
                current_val = feature_df.loc[target_ts, feature_name]
                current_time[feature_name] = current_val
                continue
            
            lookback = early_stats.get(feature_name, 0)
            if lookback == 0:
                continue
            hist_data = feature_df.loc[feature_df.index <= target_ts, feature_name]
            last_n = hist_data.dropna().tail(lookback)
            if len(last_n) < lookback:
                pad_val = last_n.iloc[-1] if len(last_n) > 0 else 0
                last_n = pd.concat([pd.Series([pad_val] * (lookback - len(last_n))), last_n])
            for t in range(lookback):
                row_features[f"{feature_name}_T{t+1}"] = last_n.iloc[t]
        
        combined_row = {**row_features, **current_time}
        X_data.append(combined_row)
    
    X_df = pd.DataFrame(X_data, index=train_timestamps_120s)
    Y_df = labels.loc[train_timestamps_120s].to_frame(name='Label')
    
    if is_first_day:
        feature_groups = {
            'candles': [],
            'momentum': [],
            'moving_averages': [],
            'bollinger_bands': [],
            'donchian': [],
            'keltner': [],
            'volatility': [],
            'trend': [],
            'regime': [],
            'heikin_ashi': [],
            'ribbon': [],
            'time': [],
            'categorical': []
        }
        
        for col in X_df.columns:
            if 'candle_' in col:
                feature_groups['candles'].append(col)
            elif any(x in col for x in ['momentum', 'rsi', 'stochastic', 'cci', 'cmo', 'zscore']):
                feature_groups['momentum'].append(col)
            elif any(x in col for x in ['sma_', 'ema_', 'wma_', 'dema_', 'tema_', 'kama_']):
                feature_groups['moving_averages'].append(col)
            elif 'bb_' in col:
                feature_groups['bollinger_bands'].append(col)
            elif 'donchian' in col:
                feature_groups['donchian'].append(col)
            elif 'keltner' in col:
                feature_groups['keltner'].append(col)
            elif any(x in col for x in ['atr_', 'std_', 'histvol', 'parkinson']):
                feature_groups['volatility'].append(col)
            elif 'macd' in col:
                feature_groups['trend'].append(col)
            elif any(x in col for x in ['chop', 'er_', 'aroon']):
                feature_groups['regime'].append(col)
            elif 'ha_' in col:
                feature_groups['heikin_ashi'].append(col)
            elif 'ribbon' in col:
                feature_groups['ribbon'].append(col)
            elif any(x in col for x in ['H_sin', 'H_cos', 'M_sin', 'M_cos']):
                feature_groups['time'].append(col)
        
        categorical_features = []
        for col in X_df.columns:
            if any(x in col for x in ['binary', 'trend', 'regime']) and 'ribbon' not in col:
                categorical_features.append(col)
        feature_groups['categorical'] = categorical_features
        
        with open(f"{OUTPUT_DIR}/feature_groups.txt", 'w') as f:
            f.write("FEATURE GROUPS\n")
            f.write("="*80 + "\n\n")
            total_features = 0
            for group_name, features_list in feature_groups.items():
                f.write(f"{group_name.upper()} ({len(features_list)} features):\n")
                for feat in sorted(features_list):
                    f.write(f"  {feat}\n")
                f.write("\n")
                total_features += len(features_list)
            f.write(f"TOTAL FEATURES: {total_features}\n")
        
        with open(f"{OUTPUT_DIR}/feature_names.txt", 'w') as f:
            for col in X_df.columns:
                f.write(f"{col}\n")
    
    categorical_cols = []
    for col in X_df.columns:
        if any(x in col for x in ['binary', 'trend']) and 'ribbon_regime' not in col:
            categorical_cols.append(col)
        elif 'ribbon_regime' in col:
            categorical_cols.append(col)
    
    numerical_cols = [col for col in X_df.columns if col not in categorical_cols]
    
    
    X_array = X_df.values
    Y_array = Y_df.values.flatten()
    
    x_path = f"{OUTPUT_DIR}/X{day_number}.npy"
    y_path = f"{OUTPUT_DIR}/Y{day_number}.npy"
    np.save(x_path, X_array)
    np.save(y_path, Y_array)
    
    stats = {
        'day': day_number,
        'ticks': len(df_tick),
        'features': X_df.shape[1],
        'samples': X_df.shape[0],
        'trades': len(trades),
        'label_0': sum(Y_array == 0),
        'label_1': sum(Y_array == 1)
    }
    
    return X_df, Y_df, stats

if __name__ == "__main__":
    print(f"\n{'='*80}")
    print(f"TRAINING DATA GENERATOR")
    print(f"Processing days {START_DAY} to {END_DAY}")
    print(f"Input: {INPUT_DIR}/ | Output: {OUTPUT_DIR}/")
    print(f"{'='*80}\n")
    
    success_count = 0
    fail_count = 0
    all_stats = []
    
    for day in tqdm(range(START_DAY, END_DAY + 1), desc="Processing days"):
        try:
            is_first = (day == START_DAY)
            X_df, Y_df, stats = create_training_data(day, is_first_day=is_first)
            all_stats.append(stats)
            success_count += 1
        except FileNotFoundError:
            fail_count += 1
            tqdm.write(f"Day {day}: File not found")
        except Exception as e:
            fail_count += 1
            tqdm.write(f"Day {day}: Error - {str(e)[:50]}")
    
    if all_stats:
        stats_df = pd.DataFrame(all_stats)
        stats_path = f"{OUTPUT_DIR}/processing_stats.csv"
        stats_df.to_csv(stats_path, index=False)
        print(f"Saved statistics: {stats_path}")
        
        print(f"\n{'='*80}")
        print(f"SUMMARY STATISTICS")
        print(f"{'='*80}")
        print(f"Total samples: {stats_df['samples'].sum()}")
        print(f"Total trades: {stats_df['trades'].sum()}")
        print(f"Label 0 (Long): {stats_df['label_1'].sum()}")
        print(f"Label 1 (Short): {stats_df['label_2'].sum()}")
        print(f"Avg samples/day: {stats_df['samples'].mean():.1f}")
        print(f"Avg features: {stats_df['features'].mean():.0f}")
    
    print(f"\n{'='*80}")
    print(f"COMPLETE: {success_count} successful, {fail_count} failed")
    print(f"Output: X{{i}}.npy and Y{{i}}.npy files in {OUTPUT_DIR}/")
    print(f"{'='*80}")