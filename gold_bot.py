#!/usr/bin/env python3
"""Bot tổng hợp thông tin vàng hằng ngày -> Gemini phân tích -> gửi Telegram.

Luồng chạy:
  1. Lấy giá/chỉ số liên thị trường (vàng, bạc, DXY, US10Y, dầu, S&P) qua yfinance
  2. Tính chỉ báo kỹ thuật cho vàng (EMA, RSI, ATR, pivot, đỉnh/đáy 20 phiên)
  3. Lấy tiêu đề tin 48h gần nhất từ Google News RSS
  4. Gửi toàn bộ cho Gemini -> nhận bản tin tiếng Việt + bias (bullish/bearish/neutral)
  5. Gửi Telegram, ghi log dự báo để hôm sau tự đối chiếu đúng/sai
"""
import calendar
import csv
import datetime as dt
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import quote_plus

import feedparser
import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

TG_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
TG_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
# Thử lần lượt các model; model nào chạy được trước thì dùng.
MODELS = [
    m
    for m in [
        os.getenv("GEMINI_MODEL"),
        "gemini-3.8-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
    ]
    if m
]
LOG_FILE = Path(os.getenv("LOG_FILE", "predictions.csv"))

NEWS_MAX_AGE_H = 48
NEWS_PER_QUERY = 6

MARKETS = {
    "Gold futures (GC=F)": "GC=F",
    "Silver (SI=F)": "SI=F",
    "DXY (USD index)": "DX-Y.NYB",
    "US 10Y yield (%)": "^TNX",
    "WTI oil": "CL=F",
    "S&P 500": "^GSPC",
}

NEWS_QUERIES = [
    "gold price",
    "Federal Reserve interest rate",
    "US inflation CPI PPI",
    "US dollar treasury yields",
    "oil prices Middle East",
]

SYSTEM_PROMPT = """Bạn là analyst thị trường vàng (XAU/USD) viết bản tin sáng bằng tiếng Việt cho một trader cá nhân.

Quy tắc:
- Chỉ dùng dữ liệu được cung cấp. Không bịa số liệu, lịch sự kiện hay trích dẫn. Thiếu dữ liệu thì nói rõ.
- Mọi số liệu về giá và % biến động chỉ lấy từ "markets" và "gold_technicals", không trích dẫn các mốc giá xuất hiện trong "headlines".
- Phân tích ngắn hạn (1-5 phiên tới). Giá GC=F là hợp đồng tương lai, lệch nhẹ so với giá giao ngay.
- Phân biệt rõ dữ kiện (có trong dữ liệu) và nhận định của bạn.

Trả về DUY NHẤT một JSON hợp lệ, không markdown, không văn bản ngoài JSON:
{"bias": "bullish|bearish|neutral", "confidence": <số nguyên 0-100>, "report": "<văn bản thuần>"}

"report" gồm các mục (văn bản thuần, không dùng ký hiệu markdown):
1) Tóm tắt giá và bối cảnh
2) Yếu tố chi phối (3-5 gạch đầu dòng, bắt đầu bằng "-")
3) Mốc kỹ thuật (hỗ trợ/kháng cự lấy từ dữ liệu pivot, đỉnh/đáy, EMA)
4) Kịch bản: tăng / đi ngang / giảm, kèm xác suất cộng lại bằng 100%
5) Sự kiện cần theo dõi (chỉ nêu những gì suy ra được từ tin tức cung cấp)
6) Nhận định cuối
Tối đa khoảng 350 từ. Dòng cuối: "Chỉ mang tính tham khảo, không phải khuyến nghị đầu tư."
"""


# ----------------------------- Dữ liệu thị trường -----------------------------
def pct(a: float, b: float) -> float:
    return (a / b - 1) * 100


def fetch_history(symbol: str, period: str) -> pd.DataFrame:
    df = yf.Ticker(symbol).history(period=period, interval="1d", auto_adjust=False)
    return df.dropna(subset=["Close"])


def market_snapshot() -> dict:
    out = {}
    for name, sym in MARKETS.items():
        try:
            c = fetch_history(sym, "1mo")["Close"]
            out[name] = {
                "last": round(float(c.iloc[-1]), 2),
                "d1_pct": round(float(pct(c.iloc[-1], c.iloc[-2])), 2),
                "d5_pct": round(float(pct(c.iloc[-1], c.iloc[-6])), 2),
            }
        except Exception as e:
            out[name] = {"error": str(e)[:100]}
    return out


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def gold_technicals() -> dict:
    df = fetch_history("GC=F", "1y")
    c, h, l = df["Close"], df["High"], df["Low"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1 / 14, adjust=False).mean()

    p = df.iloc[-2]
    pivot = (p["High"] + p["Low"] + p["Close"]) / 3
    rng = p["High"] - p["Low"]

    r2 = lambda x: round(float(x), 2)
    return {
        "close": r2(c.iloc[-1]),
        "ema20": r2(c.ewm(span=20, adjust=False).mean().iloc[-1]),
        "ema50": r2(c.ewm(span=50, adjust=False).mean().iloc[-1]),
        "ema200": r2(c.ewm(span=200, adjust=False).mean().iloc[-1]),
        "rsi14": r2(rsi(c).iloc[-1]),
        "atr14": r2(atr14.iloc[-1]),
        "high_20d": r2(h.tail(20).max()),
        "low_20d": r2(l.tail(20).min()),
        "pivot": r2(pivot),
        "r1": r2(2 * pivot - p["Low"]),
        "r2": r2(pivot + rng),
        "s1": r2(2 * pivot - p["High"]),
        "s2": r2(pivot - rng),
    }


# --------------------------------- Tin tức ---------------------------------
def fetch_news() -> list[dict]:
    cutoff = time.time() - NEWS_MAX_AGE_H * 3600
    seen, items = set(), []
    for q in NEWS_QUERIES:
        url = (
            "https://news.google.com/rss/search?q="
            f"{quote_plus(q + ' when:2d')}&hl=en-US&gl=US&ceid=US:en"
        )
        try:
            feed = feedparser.parse(url)
        except Exception:
            continue
        n = 0
        for e in feed.entries:
            title = e.get("title", "").strip()
            if not title or title in seen:
                continue
            ts = calendar.timegm(e.published_parsed) if e.get("published_parsed") else None
            if ts and ts < cutoff:
                continue
            seen.add(title)
            items.append(
                {
                    "title": title,
                    "published": dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if ts else "?",
                }
            )
            n += 1
            if n >= NEWS_PER_QUERY:
                break
    return items


# --------------------------------- Gemini ---------------------------------
def analyze(markets: dict, tech: dict, news: list[dict]) -> dict:
    payload = {
        "now_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "markets": markets,
        "gold_technicals": tech,
        "headlines": news,
    }
    client = genai.Client(api_key=GEMINI_API_KEY)
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0.3,
        max_output_tokens=4000,
        response_mime_type="application/json",
    )
    last_err = None
    for model in MODELS:
        for attempt in range(1, 4):  # Thử tối đa 3 lần mỗi model nếu máy chủ bận
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=json.dumps(payload, ensure_ascii=False),
                    config=config,
                )
                m = re.search(r"\{.*\}", resp.text or "", re.DOTALL)
                if not m:
                    raise ValueError("Gemini không trả về JSON")
                data = json.loads(m.group(0))
                if data.get("bias") not in ("bullish", "bearish", "neutral"):
                    data["bias"] = "neutral"
                return data
            except Exception as e:
                last_err = e
                print(f"Model {model} (lần {attempt}/3) lỗi: {e}")
                if attempt < 3:
                    time.sleep(15)
    raise last_err


# ------------------------- Log & đối chiếu dự báo -------------------------
def evaluate_previous(price_now: float, today: str) -> str:
    if not LOG_FILE.exists():
        return ""
    with LOG_FILE.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["date"] < today]
    if not rows:
        return ""
    r = rows[-1]
    chg = pct(price_now, float(r["price"]))
    hit = (
        (r["bias"] == "bullish" and chg > 0.2)
        or (r["bias"] == "bearish" and chg < -0.2)
        or (r["bias"] == "neutral" and abs(chg) <= 0.5)
    )
    return (
        f"Đối chiếu dự báo {r['date']}: {r['bias']} ({r['confidence']}%) -> "
        f"giá đổi {chg:+.2f}% => {'ĐÚNG' if hit else 'SAI'}"
    )


def append_log(today: str, price: float, bias: str, confidence) -> None:
    new = not LOG_FILE.exists()
    with LOG_FILE.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "price", "bias", "confidence"])
        w.writerow([today, price, bias, confidence])


# -------------------------------- Telegram --------------------------------
def send_telegram(text: str) -> None:
    for i in range(0, len(text), 4000):
        r = requests.post(
            f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
            json={"chat_id": TG_CHAT_ID, "text": text[i : i + 4000], "disable_web_page_preview": True},
            timeout=30,
        )
        r.raise_for_status()


def raw_summary(markets: dict, tech: dict) -> str:
    lines = ["(Gemini lỗi - gửi dữ liệu thô)", "", "Thị trường:"]
    for k, v in markets.items():
        lines.append(f"- {k}: {v}")
    lines += ["", f"Kỹ thuật vàng: {tech}"]
    return "\n".join(lines)


def main() -> None:
    today = dt.date.today().isoformat()
    try:
        markets = market_snapshot()
        tech = gold_technicals()
    except Exception as e:
        send_telegram(f"⚠️ Bot vàng: không lấy được dữ liệu giá ({e})")
        return
    news = fetch_news()

    header = (
        f"📊 BẢN TIN VÀNG {dt.datetime.now().strftime('%d/%m/%Y %H:%M')}\n"
        f"GC=F: {tech['close']} | RSI14: {tech['rsi14']} | ATR14: {tech['atr14']}\n"
    )
    try:
        result = analyze(markets, tech, news)
        append_log(today, tech["close"], result["bias"], result.get("confidence", ""))
        body = f"Bias: {result['bias'].upper()} (độ tin cậy {result.get('confidence', '?')}%)\n\n{result['report']}"
    except Exception as e:
        print("Lỗi Gemini:", e)
        body = raw_summary(markets, tech)

    footer = evaluate_previous(tech["close"], today)
    send_telegram("\n".join(p for p in [header, body, ("\n" + footer) if footer else ""] if p))


if __name__ == "__main__":
    main()
