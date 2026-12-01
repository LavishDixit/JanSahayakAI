"""
JanSahayak - Gemini connection test
-----------------------------------
Run from the project root:   python scripts/test_gemini.py

Shows how long a tiny request takes for each transport (rest / grpc) and model,
and whether your network can reach Google's API at all. Send me the output.
"""
import os
import time
import urllib.request
import urllib.error
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
TIMEOUT = 20


def probe_network():
    url = "https://generativelanguage.googleapis.com/"
    t = time.perf_counter()
    try:
        urllib.request.urlopen(url, timeout=10)
        status = "200"
    except urllib.error.HTTPError as e:
        status = f"{e.code} (server answered - fine)"
    except Exception as e:
        status = f"FAILED ({type(e).__name__}: {e})"
    print(f"Network probe : {status} in {time.perf_counter() - t:.2f}s")


def main():
    if not API_KEY:
        print("GEMINI_API_KEY not found in .env")
        return
    probe_network()
    print(f"\n{'transport':9}| {'model':24} | {'time':>7} | result")
    print("-" * 80)
    for transport in ("rest", "grpc"):
        genai.configure(api_key=API_KEY, transport=transport)
        for name in MODELS:
            t = time.perf_counter()
            try:
                model = genai.GenerativeModel(name)
                r = model.generate_content("Reply with the single word: OK", request_options={"timeout": TIMEOUT})
                outcome = f"OK ({r.text.strip()[:20]!r})"
            except Exception as e:
                outcome = f"ERROR {type(e).__name__}: {str(e)[:80]}"
            print(f"{transport:9}| {name:24} | {time.perf_counter() - t:6.2f}s | {outcome}")


if __name__ == "__main__":
    main()
