import requests

def fetch_pokemon_data():
    url = "http://192.168.91.246:8080"
    response = requests.get(url)

    if response.status_code == 200:
        data = response.json()
        print("Pokemon Data:", data)
    else:
        print(f"Failed to fetch data. Status code: {response.status_code}")

if __name__ == "__main__":
    fetch_pokemon_data()