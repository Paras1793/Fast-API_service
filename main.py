import os
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from google import genai
from google.genai import types
from ddgs import DDGS
from dotenv import load_dotenv

# Load API key from environment
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

try:
    # Ensure GEMINI_API_KEY is set in your .env or environment
    client = genai.Client(api_key=GEMINI_API_KEY)
except Exception as e:
    print(f"Error initializing Gemini Client: {e}")
    client = None

app = FastAPI(title="Trade Opportunities API")


# Rate limiting (5 requests/minute per IP)
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Main end point that accepts a sector name and returns a structured market analysis report
# with current trade opportunities
@app.get("/analyze/{sector}")
@limiter.limit("5/minute")
async def analyze_sector(sector: str,request: Request):
    # Collect market data using DuckDuckGo-search Python Package
    try:
        query: str = f"{sector} sector India current market"
        results = DDGS.news(keyword=query,max_results=5)
        structured_results = []
        for item in results:
            structured_results.append({
                "title": item.get("title"),
                "source": item.get("source"),
                "url": item.get("url"),
                "date": item.get("date")
            })
    except Exception:
        raise HTTPException(status_code=502, detail="Could not fetch market data")

    # Analyze with Gemini
    try:
        report = await analyze_with_ai(sector, structured_results)
    except Exception:
        raise HTTPException(status_code=503, detail="AI service unavailable")
    # Return Markdown
    return {"report": report}


async def analyze_with_ai(sector: str, market_data: list):
    prompt = (
            f"You are a market analyst. Based on the following recent data for the sector "
            f"**{sector}**, generate a Markdown report with:\n"
            f"- Key trends\n- Opportunities\n- Risks\n- Future outlook\n\n"
            "Here is the raw data and go through the links provided in raw data:\n"
            + "\n".join(f"- {item}" for item in market_data)
    )
    contents = [types.Content(parts=[types.Part(text=prompt)])]
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=contents,
        config=types.GenerateContentConfig(
            temperature=0.7,
            max_output_tokens=600,
        ),
    )
    return response.text

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,     # enables debug mode auto-reload
        log_level="debug"
    )




