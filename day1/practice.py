import json

import requests


def filter_rows(rows, **criteria):
    result = []

    for r in rows:
        matches = True

        for k, v in criteria.items():  # tuple unpacking [{},{}] k-key  v-value
            if r.get(k) != v:
                matches = False
                break

        if matches:
            result.append(r)

    return result


jobs = [
    {"title": "AI Engineer", "city": "Bangalore", "remote": True},
    {"title": "ML Engineer", "city": "Pune", "remote": True},
    {"title": "AI Dev", "city": "Bangalore", "remote": True},
    {"title": "AI Full stack Dev", "city": "Bangalore", "remote": False},
]


print(filter_rows(jobs, city="Bangalore", remote=True))

response = requests.get("https://api.github.com/repos/astral-sh/uv", timeout=10)

response.raise_for_status()  # turns 4xx/5xx into an exception

data = response.json()  # same as json.loads(r.text)
print(
    response.status_code,
    data["full_name"],
    data["stargazers_count"],
    data["license"]["spdx_id"],
)
print(json.dumps(data["owner"], indent=2)[:200])
