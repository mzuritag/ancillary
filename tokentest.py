import requests
token = "94194f086ce123d1b795e48e5daac827e996436f0b6d23494038dbd6c97e6d47"
r = requests.get(
    "https://api.esios.ree.es/indicators/1001",
    headers={
        "Accept": "application/json; application/vnd.esios-api-v2+json",
        "Content-Type": "application/json",
        "Authorization": f"Token token={token}",
    },verify=False,
    timeout=10
)
print(r.status_code)
print(r.json())
