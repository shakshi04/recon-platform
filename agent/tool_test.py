
import ollama

def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return f"Sunny in {city}"

resp = ollama.chat(
    model="llama3.1",
    messages=[
        {"role": "user", "content": "What's the weather in Toronto?"}
    ],
    tools=[get_weather],
)

print(resp.message)
