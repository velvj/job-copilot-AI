from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()  # reads GEMINI_API_KEY from the environment automatically

for m in client.models.list():
    if "flash" in m.name:
        print(m.name)
