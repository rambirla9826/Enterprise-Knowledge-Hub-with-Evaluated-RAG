import requests

url = "http://127.0.0.1:8080/ask"
payload = {"query": "How many paid leave days do employees receive?"}

print("Sending request to backend...")
try:
    response = requests.post(url, json=payload)
    print("\n--- API RESPONSE ---")
    print(f"Status Code: {response.status_code}")
    print("Data:", response.json())
except Exception as e:
    print(f"\nConnection Error: {e}")