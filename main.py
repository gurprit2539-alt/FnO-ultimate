# ==============================================================================
# F&O ULTRA PRO MAX v22.0 - STRICT BREAKOUT & RETEST EDITION
# Alerting scanner only. It does NOT place trades.
# Test with backtesting and paper trading before using live.
# ==============================================================================

import datetime
import time
import os
import warnings
import requests
import pytz
import yfinance as yf
import pandas as pd

warnings.filterwarnings("ignore")

# ==============================================================================
# SETTINGS
# ==============================================================================
IST = pytz.timezone("Asia/Kolkata")

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

MAX_ALERTS_PER_DAY = 5
SCAN_INTERVAL_MINUTES = 5

START_TIME = datetime.time(9, 30)
NO_ENTRY_AFTER = datetime.time(15, 20)
SHUTDOWN_TIME = datetime.time(15, 41)

MIN_VIX = 11.0
MIN_ATR_POINTS = 8.0
MAX_EMA_DISTANCE_ATR = 2.5

ADX_MIN = 22.0
RSI_CE_MIN = 55.0
RSI_CE_MAX = 68.0
RSI_PE_MIN = 32.0
RSI_PE_MAX = 45.0

BREAKOUT_LOOKBACK = 6
BREAKOUT_BUFFER_ATR = 0.10
RETEST_TOLERANCE_ATR = 0.20
COOLDOWN_CANDLES = 3

VOLUME_MULTIPLIER = 1.05
USE_VOLUME_CONFIRMATION = True

USE_PCR_VETO = True
PCR_BEARISH_CE_BLOCK = 0.65
PCR_BULLISH_PE_BLOCK = 1.50

STOP_LOSS_ATR_MULTIPLIER = 1.2
TARGET_ATR_MULTIPLIER = 2.0

ALERTS_SENT_TODAY = 0
TODAYS_DATE = None
LAST_SIGNAL_DIRECTION = None
LAST_SIGNAL_BAR = None
LAST_SIGNAL_BAR_POSITION = -999999


# ==============================================================================
# TELEGRAM
# ==============================================================================
def send_telegram_msg(message):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[CONFIG ERROR] Telegram secrets are missing.")
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "Markdown"
    }

    try:
        response = requests.post(url, json=payload, timeout=15)
        if response.status_code == 200:
            print("[SUCCESS] Telegram alert sent.")
            return True
        print(f"[TELEGRAM ERROR] {response.status_code}: {response.text[:400]}")
    except Exception as exc:
        print(f"[TELEGRAM CONNECTION ERROR] {exc}")

    return False


def fire_startup_test():
    now_str = datetime.datetime.now(IST).strftime("%d-%b-%Y %I:%M:%S %p IST")
    message = (
        "*F&O ULTRA PRO MAX v22.0 ACTIVE*\n\n"
        "Strict breakout + retest scanner started.\n"
        f"Time: {now_str}\n"
        f"Daily alert cap: {MAX_ALERTS_PER_DAY}\n"
        "Filters: EMA20/50, ADX, DI, RSI, ATR, retest, volume proxy.\n"
        "Alerts are not guaranteed winning trades."
    )
    send_telegram_msg(message)


# ==============================================================================
# DATA HELPERS
# ==============================================================================
def normalize_yf_frame(df):
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()

    if isinstance(df.columns, pd.MultiIndex):
        price_names = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
        level0 = set(df.columns.get_level_values(0))
        level1 = set(df.columns.get_level_values(1))

        if price_names.intersection(level0):
            df.columns = df.columns.get_level_values(0)
        elif price_names.intersection(level1):
            df.columns = df.columns.get_level_values(1)

    df = df.loc[:, ~pd.Index(df.columns).duplicated()]

    required = ["Open", "High", "Low", "Close"]
    if not all(col in df.columns for col in required):
        return pd.DataFrame()

    try:
        if df.index.tz is None:
            df.index = df.index.tz_localize(IST)
        else:
            df.index = df.index.tz_convert(IST)
    except Exception:
        return pd.DataFrame()

    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.dropna(subset=required)


def download_intraday(ticker, period="5d"):
    try:
        raw = yf.download(
            ticker,
            period=period,
            interval="5m",
            progress=False,
            threads=False,
            auto_adjust=False
        )
        return normalize_yf_frame(raw)
    except Exception as exc:
        print(f"[DATA ERROR] {ticker}: {exc}")
        return pd.DataFrame()


def scalar(value, default=0.0):
    try:
        result = float(value)
        if pd.isna(result):
            return default
        return result
    except Exception:
        return default


def closed_candles(df, now_ist):
    if df.empty:
        return df

    current_block_start = now_ist.replace(
        minute=(now_ist.minute // 5) * 5,
        second=0,
        microsecond=0
    )
    return df[df.index < current_block_start].copy()


# ==============================================================================
# INDICATORS
# ==============================================================================
def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period, adjust=False, min_periods=period
    ).mean()
    avg_loss = loss.ewm(
        alpha=1 / period, adjust=False, min_periods=period
    ).mean()

    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))

    # Handle one-way moves explicitly.
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0)
    return rsi.fillna(50)


def add_indicators(df):
    df = df.copy()

    df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA_50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["RSI_14"] = calculate_rsi(df["Close"], 14)

    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs()
        ],
        axis=1
    ).max(axis=1)

    df["ATR_14"] = tr.ewm(
        alpha=1 / 14, adjust=False, min_periods=14
    ).mean()

    # Wilder Directional Movement / ADX
    up_move = df["High"].diff()
    down_move = -df["Low"].diff()

    plus_dm = up_move.where(
        (up_move > down_move) & (up_move > 0), 0.0
    )
    minus_dm = down_move.where(
        (down_move > up_move) & (down_move > 0), 0.0
    )

    plus_smoothed = plus_dm.ewm(
        alpha=1 / 14, adjust=False, min_periods=14
    ).mean()
    minus_smoothed = minus_dm.ewm(
        alpha=1 / 14, adjust=False, min_periods=14
    ).mean()

    safe_atr = df["ATR_14"].replace(0, float("nan"))
    df["PLUS_DI"] = 100 * plus_smoothed / safe_atr
    df["MINUS_DI"] = 100 * minus_smoothed / safe_atr

    di_sum = (df["PLUS_DI"] + df["MINUS_DI"]).replace(0, float("nan"))
    dx = 100 * (df["PLUS_DI"] - df["MINUS_DI"]).abs() / di_sum

    df["ADX_14"] = dx.ewm(
        alpha=1 / 14, adjust=False, min_periods=14
    ).mean()

    # NIFTYBEES volume is only a proxy; it is not NIFTY index volume.
    typical = (df["High"] + df["Low"] + df["Close"]) / 3
    if "Volume" in df.columns:
        df["PV_PROXY"] = typical * df["Volume"]
        df["VWAP_PROXY"] = (
            df.groupby(df.index.date)["PV_PROXY"].cumsum()
            / df.groupby(df.index.date)["Volume"].cumsum().replace(0, float("nan"))
        )
    else:
        df["VWAP_PROXY"] = float("nan")

    # The range excludes the candle being evaluated.
    df["PREV_RANGE_HIGH"] = (
        df["High"].rolling(BREAKOUT_LOOKBACK).max().shift(1)
    )
    df["PREV_RANGE_LOW"] = (
        df["Low"].rolling(BREAKOUT_LOOKBACK).min().shift(1)
    )

    return df


# ==============================================================================
# OPTIONAL NSE PCR CHECK
# ==============================================================================
def get_nse_option_chain():
    url = "https://www.nseindia.com/api/option-chain-indices?symbol=NIFTY"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/120.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/option-chain"
    }

    try:
        session = requests.Session()
        session.get("https://www.nseindia.com", headers=headers, timeout=8)
        response = session.get(url, headers=headers, timeout=8)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        print(f"[PCR WARNING] NSE option chain unavailable: {exc}")
        return None


def analyze_oi_data(spot_price):
    data = get_nse_option_chain()
    if not data:
        return None, "PCR unavailable"

    try:
        records = data["records"]["data"]
        expiries = data["records"]["expiryDates"]
        if not expiries:
            return None, "Expiry unavailable"

        nearest_expiry = expiries[0]
        atm = round(spot_price / 50) * 50
        ce_oi = 0.0
        pe_oi = 0.0

        for item in records:
            if item.get("expiryDate") != nearest_expiry:
                continue

            strike = scalar(item.get("strikePrice"))
            if abs(strike - atm) <= 250:
                ce_oi += scalar(item.get("CE", {}).get("openInterest", 0))
                pe_oi += scalar(item.get("PE", {}).get("openInterest", 0))

        if ce_oi <= 0:
            return None, "PCR data insufficient"

        pcr = round(pe_oi / ce_oi, 2)
        return pcr, f"PCR {pcr} (nearest expiry, ATM +/-250)"
    except Exception as exc:
        print(f"[PCR PARSE WARNING] {exc}")
        return None, "PCR parsing unavailable"


# ==============================================================================
# DAILY STATE
# ==============================================================================
def check_daily_reset():
    global ALERTS_SENT_TODAY, TODAYS_DATE
    global LAST_SIGNAL_DIRECTION, LAST_SIGNAL_BAR, LAST_SIGNAL_BAR_POSITION

    today = datetime.datetime.now(IST).date()

    if TODAYS_DATE != today:
        TODAYS_DATE = today
        ALERTS_SENT_TODAY = 0
        LAST_SIGNAL_DIRECTION = None
        LAST_SIGNAL_BAR = None
        LAST_SIGNAL_BAR_POSITION = -999999
        print(f"[NEW DAY] Counters reset for {today}.")


def send_daily_brief():
    message = (
        "*V22.0 DAILY BRIEF*\n\n"
        f"Alerts sent: {ALERTS_SENT_TODAY}\n"
        f"Daily alert cap: {MAX_ALERTS_PER_DAY}\n"
        "Scanner shutting down for the day.\n\n"
        "Alerts are not executed trades or guaranteed profitable trades."
    )
    send_telegram_msg(message)


# ==============================================================================
# BREAKOUT + RETEST VALIDATION
# ==============================================================================
def validate_breakout_retest(nifty):
    """
    Uses the last three closed candles:
      - prior: candle before breakout
      - breakout: candle that closes beyond its prior range
      - current: following candle that retests and holds that SAME level
    """
    if len(nifty) < 3:
        return False, False, "Not enough candles"

    prior = nifty.iloc[-3]
    breakout = nifty.iloc[-2]
    current = nifty.iloc[-1]

    close = scalar(current["Close"])
    open_price = scalar(current["Open"])
    high = scalar(current["High"])
    low = scalar(current["Low"])

    breakout_close = scalar(breakout["Close"])
    breakout_high = scalar(breakout["High"])
    breakout_low = scalar(breakout["Low"])

    level_high = scalar(breakout["PREV_RANGE_HIGH"], float("nan"))
    level_low = scalar(breakout["PREV_RANGE_LOW"], float("nan"))

    breakout_atr = scalar(breakout["ATR_14"])
    current_atr = scalar(current["ATR_14"])

    if pd.isna(level_high) or pd.isna(level_low) or breakout_atr <= 0 or current_atr <= 0:
        return False, False, "Breakout levels unavailable"

    buffer_points = breakout_atr * BREAKOUT_BUFFER_ATR
    tolerance = current_atr * RETEST_TOLERANCE_ATR

    # Require previous candle to be on the non-breakout side of the SAME level.
    bullish_breakout = (
        breakout_close > level_high + buffer_points
        and scalar(prior["Close"]) <= level_high
    )
    bearish_breakout = (
        breakout_close < level_low - buffer_points
        and scalar(prior["Close"]) >= level_low
    )

    # Current candle must revisit the breakout level and close back beyond it.
    bullish_retest = (
        bullish_breakout
        and low <= level_high + tolerance
        and close > level_high
        and close > open_price
        and (close - open_price) / max(high - low, 0.01) >= 0.35
    )

    bearish_retest = (
        bearish_breakout
        and high >= level_low - tolerance
        and close < level_low
        and close < open_price
        and (open_price - close) / max(high - low, 0.01) >= 0.35
    )

    reason = (
        f"Breakout levels H={level_high:.2f}, L={level_low:.2f}; "
        f"retest tolerance={tolerance:.2f}"
    )
    return bullish_retest, bearish_retest, reason


# ==============================================================================
# SCANNER
# ==============================================================================
def run_scan():
    global ALERTS_SENT_TODAY
    global LAST_SIGNAL_DIRECTION, LAST_SIGNAL_BAR, LAST_SIGNAL_BAR_POSITION

    now_ist = datetime.datetime.now(IST)
    print(f"\n[SCAN v22.0] {now_ist.strftime('%I:%M:%S %p IST')}")

    if ALERTS_SENT_TODAY >= MAX_ALERTS_PER_DAY:
        print("[ALERT CAP] Daily limit reached.")
        return

    if now_ist.time() >= NO_ENTRY_AFTER:
        print("[EOD SHIELD] No new entries after 03:20 PM.")
        return

    # 1. NIFTY spot
    nifty = closed_candles(download_intraday("^NSEI"), now_ist)
    if len(nifty) < 80:
        print("[DATA] Not enough closed NIFTY candles.")
        return

    # 2. NIFTYBEES volume proxy
    bees = closed_candles(download_intraday("NIFTYBEES.NS"), now_ist)
    if bees.empty or "Volume" not in bees.columns:
        print("[VOLUME] NIFTYBEES proxy unavailable; signal blocked.")
        return

    nifty["Volume"] = bees["Volume"].reindex(nifty.index).fillna(0)

    # 3. VIX
    vix_df = closed_candles(download_intraday("^INDIAVIX"), now_ist)
    if vix_df.empty:
        print("[VIX] VIX unavailable; scan skipped.")
        return

    live_vix = scalar(vix_df["Close"].iloc[-1])
    if live_vix < MIN_VIX:
        print(f"[VIX] {live_vix:.2f} below minimum {MIN_VIX:.2f}.")
        return

    # 4. Previous completed daily high/low
    try:
        daily_raw = yf.download(
            "^NSEI",
            period="10d",
            interval="1d",
            progress=False,
            threads=False,
            auto_adjust=False
        )
        daily = normalize_yf_frame(daily_raw)
    except Exception as exc:
        print(f"[DAILY DATA WARNING] {exc}")
        daily = pd.DataFrame()

    if len(daily) >= 2:
        previous_day_high = scalar(daily["High"].iloc[-2])
        previous_day_low = scalar(daily["Low"].iloc[-2])
    else:
        previous_day_high = None
        previous_day_low = None

    # 5. Indicators
    nifty = add_indicators(nifty)
    required = [
        "EMA_20", "EMA_50", "RSI_14", "ATR_14",
        "PLUS_DI", "MINUS_DI", "ADX_14",
        "PREV_RANGE_HIGH", "PREV_RANGE_LOW"
    ]
    nifty = nifty.dropna(subset=required)

    if len(nifty) < 3:
        print("[INDICATORS] Insufficient indicator history.")
        return

    current = nifty.iloc[-1]
    previous = nifty.iloc[-2]
    bar_time = nifty.index[-1]
    bar_position = len(nifty) - 1

    close = scalar(current["Close"])
    open_price = scalar(current["Open"])
    high = scalar(current["High"])
    low = scalar(current["Low"])

    ema20 = scalar(current["EMA_20"])
    ema50 = scalar(current["EMA_50"])
    rsi = scalar(current["RSI_14"])
    atr = scalar(current["ATR_14"])
    adx = scalar(current["ADX_14"])
    previous_adx = scalar(previous["ADX_14"])
    plus_di = scalar(current["PLUS_DI"])
    minus_di = scalar(current["MINUS_DI"])

    if atr < MIN_ATR_POINTS:
        print(f"[ATR] {atr:.2f} below minimum {MIN_ATR_POINTS:.2f}.")
        return

    if abs(close - ema20) / atr > MAX_EMA_DISTANCE_ATR:
        print("[EXTENSION] Price too far from EMA20.")
        return

    # 6. Volume confirmation: fail closed if proxy is zero/missing.
    recent_volume = scalar(current["Volume"])
    average_volume = scalar(
        nifty["Volume"].rolling(10).mean().shift(1).iloc[-1]
    )

    if USE_VOLUME_CONFIRMATION:
        if recent_volume <= 0 or average_volume <= 0:
            print("[VOLUME] Valid volume proxy unavailable; signal blocked.")
            return

        volume_ok = recent_volume >= average_volume * VOLUME_MULTIPLIER
        if not volume_ok:
            print(
                f"[VOLUME] Insufficient: {recent_volume:.0f} vs "
                f"required {average_volume * VOLUME_MULTIPLIER:.0f}."
            )
            return
    else:
        volume_ok = True

    # 7. Trend strength and direction
    adx_ok = adx >= ADX_MIN and adx > previous_adx
    if not adx_ok:
        print(
            f"[ADX] Filtered: ADX={adx:.2f}, previous={previous_adx:.2f}; "
            f"need >= {ADX_MIN:.1f} and rising."
        )
        return

    # 8. Strict breakout + retest
    bullish_retest, bearish_retest, retest_note = validate_breakout_retest(nifty)

    print(
        f"NIFTY={close:.2f} | EMA20={ema20:.2f} | EMA50={ema50:.2f} | "
        f"RSI={rsi:.1f} | ADX={adx:.1f} | +DI={plus_di:.1f} | "
        f"-DI={minus_di:.1f} | ATR={atr:.1f} | VIX={live_vix:.2f}"
    )
    print(f"[RETEST] {retest_note}")

    # 9. Optional PCR veto
    pcr, pcr_note = analyze_oi_data(close)

    signal = None
    logic = ""

    # CE conditions
    if (
        bullish_retest
        and close > ema20
        and ema20 > ema50
        and plus_di > minus_di
        and RSI_CE_MIN <= rsi <= RSI_CE_MAX
    ):
        if (
            previous_day_high is not None
            and 0 < (previous_day_high - close) < atr * 0.35
        ):
            print("[CE BLOCKED] Too close to previous-day high.")
        elif USE_PCR_VETO and pcr is not None and pcr < PCR_BEARISH_CE_BLOCK:
            print(f"[CE BLOCKED] Bearish PCR extreme: {pcr}.")
        else:
            signal = "CE"
            logic = "Bullish breakout retest + EMA trend + rising ADX + DI + RSI"

    # PE conditions
    elif (
        bearish_retest
        and close < ema20
        and ema20 < ema50
        and minus_di > plus_di
        and RSI_PE_MIN <= rsi <= RSI_PE_MAX
    ):
        if (
            previous_day_low is not None
            and 0 < (close - previous_day_low) < atr * 0.35
        ):
            print("[PE BLOCKED] Too close to previous-day low.")
        elif USE_PCR_VETO and pcr is not None and pcr > PCR_BULLISH_PE_BLOCK:
            print(f"[PE BLOCKED] Bullish PCR extreme: {pcr}.")
        else:
            signal = "PE"
            logic = "Bearish breakdown retest + EMA trend + rising ADX + DI + RSI"

    if signal is None:
        print("[NO SIGNAL] All strict conditions were not met.")
        return

    # 10. Duplicate / cooldown protection
    if LAST_SIGNAL_BAR == bar_time:
        print("[DUPLICATE] Same candle already alerted.")
        return

    candles_since_last = bar_position - LAST_SIGNAL_BAR_POSITION
    if (
        LAST_SIGNAL_DIRECTION == signal
        and candles_since_last < COOLDOWN_CANDLES
    ):
        print(
            f"[COOLDOWN] {signal} blocked: "
            f"{candles_since_last}/{COOLDOWN_CANDLES} candles."
        )
        return

    # 11. Previous-day level proximity and spot risk levels
    atm_strike = round(close / 50) * 50

    if signal == "CE":
        stop_loss = close - atr * STOP_LOSS_ATR_MULTIPLIER
        target = close + atr * TARGET_ATR_MULTIPLIER
    else:
        stop_loss = close + atr * STOP_LOSS_ATR_MULTIPLIER
        target = close - atr * TARGET_ATR_MULTIPLIER

    candle_text = bar_time.strftime("%d-%b-%Y %I:%M %p IST")
    volume_text = (
        f"NIFTYBEES proxy volume {recent_volume:.0f} / "
        f"10-candle avg {average_volume:.0f}"
    )

    message = (
        "*F&O ULTRA PRO MAX v22.0*\n\n"
        f"Action: *BUY NIFTY {signal}*\n"
        f"Suggested strike: *{atm_strike} {signal} (ATM)*\n"
        f"NIFTY spot: {close:.2f}\n"
        f"Closed candle: {candle_text}\n\n"
        f"Logic: {logic}\n"
        f"RSI: {rsi:.1f} | ADX: {adx:.1f} | "
        f"+DI: {plus_di:.1f} | -DI: {minus_di:.1f}\n"
        f"ATR: {atr:.1f} | VIX: {live_vix:.2f}\n"
        f"OI/PCR: {pcr_note}\n"
        f"Volume: {volume_text}\n\n"
        f"Suggested NIFTY SPOT SL: {stop_loss:.2f}\n"
        f"Suggested NIFTY SPOT target: {target:.2f}\n"
        f"Risk/reward: 1 : "
        f"{TARGET_ATR_MULTIPLIER / STOP_LOSS_ATR_MULTIPLIER:.2f}\n\n"
        f"Daily alerts: {ALERTS_SENT_TODAY + 1}/{MAX_ALERTS_PER_DAY}\n\n"
        "Important: SL/target are NIFTY SPOT reference levels, not option "
        "premium levels. Verify option premium, liquidity and spread. "
        "This is an alert, not a trade instruction or guaranteed-profit signal."
    )

    print(f"[SIGNAL] Confirmed {signal} setup.")
    sent = send_telegram_msg(message)

    if sent:
        ALERTS_SENT_TODAY += 1
        LAST_SIGNAL_DIRECTION = signal
        LAST_SIGNAL_BAR = bar_time
        LAST_SIGNAL_BAR_POSITION = bar_position


# ==============================================================================
# MAIN LOOP
# ==============================================================================
if __name__ == "__main__":
    print("=" * 72)
    print("F&O ULTRA PRO MAX v22.0 - STRICT BREAKOUT & RETEST")
    print("=" * 72)

    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        raise RuntimeError(
            "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID. "
            "Add both under GitHub repository Settings > Secrets and variables "
            "> Actions."
        )

    fire_startup_test()

    daily_brief_sent_for = None

    while True:
        now_ist = datetime.datetime.now(IST)
        today = now_ist.date()

        if now_ist.weekday() >= 5:
            print("[WEEKEND] Scanner stopped.")
            break

        check_daily_reset()

        if now_ist.time() >= SHUTDOWN_TIME:
            if daily_brief_sent_for != today:
                send_daily_brief()
                daily_brief_sent_for = today
            print("[SHUTDOWN] 03:41 PM IST reached.")
            break

        if now_ist.time() < START_TIME:
            target = now_ist.replace(
                hour=START_TIME.hour,
                minute=START_TIME.minute,
                second=0,
                microsecond=0
            )
            wait_seconds = max(10, (target - now_ist).total_seconds())
            print(f"[WAIT] Until 09:30 AM IST ({int(wait_seconds)} seconds).")
            time.sleep(wait_seconds)
            continue

        if now_ist.time() < NO_ENTRY_AFTER:
            try:
                run_scan()
            except Exception as exc:
                print(f"[SCANNER ERROR] {exc}")

        # Align next scan to the next 5-minute boundary + 20 seconds.
        now_ist = datetime.datetime.now(IST)
        next_minute = (
            (now_ist.minute // SCAN_INTERVAL_MINUTES) + 1
        ) * SCAN_INTERVAL_MINUTES

        if next_minute >= 60:
            next_scan = (
                now_ist.replace(second=20, microsecond=0)
                + datetime.timedelta(hours=1)
            ).replace(minute=0)
        else:
            next_scan = now_ist.replace(
                minute=next_minute,
                second=20,
                microsecond=0
            )

        if next_scan <= now_ist:
            next_scan += datetime.timedelta(minutes=SCAN_INTERVAL_MINUTES)

        sleep_seconds = max(5, (next_scan - now_ist).total_seconds())
        print(
            f"[WAIT] Next scan {next_scan.strftime('%I:%M:%S %p IST')} "
            f"({int(sleep_seconds)} seconds)."
        )
        time.sleep(sleep_seconds)
