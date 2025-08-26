import requests

url = "http://localhost:5000/predict"
data = {"message": "Congratulations! You have won a free ticket."}

response = requests.post(url, json=data)
print("Status Code:", response.status_code)
print("Response JSON:", response.json())
