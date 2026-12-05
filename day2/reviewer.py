from google.genai import types
from llm import generate

SYSTEM = """You are a strict senior Python code reviewer.
List at most 3 issues, most severe first: line, problem, fix.
If the code is fine, reply exactly: LGTM."""

snippets = [
    "def add_item(item, items=[]):\n    items.append(item)\n    return items",
    "result = my_list.sort()\nprint(result[0])",
    "try:\n    x = int(input())\nexcept:\n    pass",
]

for code in snippets:
    print("_" * 40)
    print(generate(code, types.GenerateContentConfig(system_instruction=SYSTEM)).text)
