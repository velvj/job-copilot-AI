import os

import httpx
import requests
from agent import run_agent
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag.answer import answer

load_dotenv()
app = FastAPI(title="Job Copilot")

JOKE_URL = "https://v2.jokeapi.dev/joke/Programming?type=twopart&safe-mode"


@app.get("/health")
def health():
    return {"status": "ok", "key_loaded": bool(os.getenv("GEMINI_API_KEY"))}


@app.get("/joke")
def joke():
    r = requests.get(JOKE_URL, timeout=10)
    if r.status_code != 200:
        raise HTTPException(502, "Joke API is down")
    data = r.json()
    return {"setup": data["setup"], "punchline": data["delivery"]}


@app.get("/joke-async")
async def joke_async():
    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.get(JOKE_URL)
        data = r.json()
        return {"setup": data["setup"], "punchline": data["delivery"]}


class GreetIn(BaseModel):
    name: str


@app.post("/greet")
def greet(body: GreetIn):
    print(f"Hello, {body.name}!")
    return {"message": f"Hello, {body.name}!"}


class AskIn(BaseModel):
    question: str
    mode: str = "hybrid"


@app.post("/ask")
def ask(body: AskIn):
    return answer(body.question, body.mode)


@app.post("/agent")
def agent_route(body: AskIn):
    return run_agent(body.question, verbose=False)
