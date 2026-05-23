import os
import requests

url = "https://gw.claudeapi.com/v1/messages"
token = "sk-wX1S9m9quxycaAUQzg393YzcTgJ9JRqDbYHZaGkPK2x7QHXg"

headers = {
    "x-api-key": token,
    "anthropic-version": "2023-06-01",
    "content-type": "application/json"
}
data = {
    "model": "claude-sonnet-4-6", # Using Sonnet 4.6!
    "max_tokens": 100,
    "messages": [{"role": "user", "content": "Hi, who are you? Respond in 5 words."}]
}
try:
    r = requests.post(url, headers=headers, json=data)
    print(f"Status: {r.status_code}")
    print(f"Response: {r.text}")
except Exception as e:
    print(f"Failed: {e}")
