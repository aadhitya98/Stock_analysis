from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag import RAG
from stock_analysis import router as stock_router
import yfinance as yf

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5174"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# change this accordingly, whoever is running the code should include their own path to the csv folder
rag = RAG(csv_folder="/Users/aadhityaa/Documents/GitHub/Stock_analysis/csvs")


class ChatRequest(BaseModel):
    query: str


@app.get("/")
def root():
    return {"message": "Warren Buffett Stock Analysis API"}


@app.get("/api/quotes")
def get_quotes(symbols: str):
    sym_list = symbols.split(",")
    tickers = yf.Tickers(" ".join(sym_list))
    result = []
    for sym in sym_list:
        try:
            info = tickers.tickers[sym].fast_info
            price = round(info.last_price, 2)
            prev  = info.previous_close
            chg   = round(((price - prev) / prev) * 100, 2) if prev else 0.0
            result.append({
                "symbol": sym,
                "regularMarketPrice": price,
                "regularMarketChangePercent": chg,
            })
        except Exception:
            result.append({
                "symbol": sym,
                "regularMarketPrice": None,
                "regularMarketChangePercent": None,
            })
    return {"quoteResponse": {"result": result}}


@app.post("/chat")
def chat(request: ChatRequest):
    response = rag.answer_question(request.query)
    return {"response": response}


app.include_router(stock_router, prefix="/stock", tags=["Stock Analysis"])