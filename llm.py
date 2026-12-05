import os
import random
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors

load_dotenv()
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
client = genai.Client()


def generate(contents, config=None, retries=4):
    """Call Gemini; retry with exponential backoff on rate limits / server errors."""  # doc string """ """
    for attempt in range(retries):
        try:
            return client.models.generate_content(
                model=MODEL, contents=contents, config=config
            )
        except errors.APIError as err:
            if err.code in (429, 500, 503) and attempt < retries - 1:
                # wait = 2**attempt * 2  # Exponential backoff
                base_wait = min(2 * (2**attempt), 30)
                jitter = random.uniform(
                    0, 1
                )  # Add random jitter to avoid multiple clients retrying at exactly the same time.
                wait = base_wait + jitter
                print(f"[retry] HTTP {err.code} , waiting {wait}s")
                time.sleep(wait)
            else:
                raise
