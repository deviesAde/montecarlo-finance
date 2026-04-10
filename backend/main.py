from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import yfinance as yf
import pandas as pd

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class SimRequest(BaseModel):
    ticker: str
    days: int = 30
    simulations: int = 500

@app.post("/simulate")
def simulate(req: SimRequest):
    try:
        df = yf.download(req.ticker, period="1y", progress=False)
    except Exception as e:
        from fastapi import HTTPException
        raise HTTPException(status_code=500, detail=f"Gagal koneksi ke Yahoo Finance: {str(e)}")

    if df.empty:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail=f"Ticker '{req.ticker}' tidak ditemukan atau tidak ada data.")

    try:
        if isinstance(df.columns, pd.MultiIndex):
            if "Close" in df.columns.get_level_values(0):
                prices = df.xs("Close", axis=1, level=0).iloc[:, 0].dropna().values
            else:
                df.columns = df.columns.get_level_values(0)
                prices = df["Close"].dropna().values.flatten()
        else:
            prices = df["Close"].dropna().values.flatten()
            
        prices = prices.astype(float)
    except Exception as e:
        from fastapi import HTTPException
        raise HTTPException(status_code=500, detail=f"Gagal memproses data saham: {str(e)}")

    if len(prices) < 2:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="Data historis tidak cukup untuk simulasi")

    try:
        log_returns = np.log(prices[1:] / prices[:-1])
        mu = float(np.mean(log_returns))
        sigma = float(np.std(log_returns))
        last_price = float(prices[-1])
    except Exception as e:
        from fastapi import HTTPException
        raise HTTPException(status_code=500, detail=f"Gagal menghitung statistik: {str(e)}")

    try:
        shocks = np.random.normal(mu, sigma, (req.simulations, req.days))
        cumulative_log_returns = np.cumsum(shocks, axis=1)
        paths = last_price * np.exp(cumulative_log_returns)
        starting_prices = np.full((req.simulations, 1), last_price)
        results = np.hstack([starting_prices, paths])
    except Exception as e:
        from fastapi import HTTPException
        raise HTTPException(status_code=500, detail=f"Gagal menjalankan simulasi: {str(e)}")

    final_prices = results[:, -1]

    return {
        "ticker": req.ticker,
        "last_price": round(last_price, 2),
        "days": req.days,
        "simulations": req.simulations,
        "percentile_10": round(float(np.percentile(final_prices, 10)), 2),
        "percentile_50": round(float(np.percentile(final_prices, 50)), 2),
        "percentile_90": round(float(np.percentile(final_prices, 90)), 2),
        "paths": results[:50].tolist()
    }