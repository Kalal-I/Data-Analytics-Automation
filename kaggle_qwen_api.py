import os
import re
import time
import secrets
import shutil
import subprocess
import threading
import requests
import uvicorn

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

# --------------------------------------------------
# 1. Install required software quietly if missing
# --------------------------------------------------

if not shutil.which("ollama"):
    subprocess.run(
        ["bash", "-lc",
         "apt-get update -qq && apt-get install -y -qq zstd"],
        check=True,
        stdout=subprocess.DEVNULL
    )
    subprocess.run(
        ["bash", "-lc", "curl -fsSL https://ollama.com/install.sh | sh"],
        check=True,
        stdout=subprocess.DEVNULL
    )

if not os.path.exists("/usr/local/bin/cloudflared"):
    subprocess.run(
        ["wget", "-q",
         "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
         "-O", "/usr/local/bin/cloudflared"],
        check=True
    )
    os.chmod("/usr/local/bin/cloudflared", 0o755)

subprocess.run(
    ["pip", "install", "-q", "fastapi", "uvicorn", "requests"],
    check=True,
    stdout=subprocess.DEVNULL
)

# --------------------------------------------------
# 2. Stop previous API/tunnel if rerunning this cell
# --------------------------------------------------

if "api_server" in globals():
    api_server.should_exit = True

if "api_thread" in globals() and api_thread.is_alive():
    api_thread.join(timeout=10)

if "tunnel_process" in globals() and tunnel_process.poll() is None:
    tunnel_process.terminate()
    try:
        tunnel_process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        tunnel_process.kill()

# --------------------------------------------------
# 3. Start Ollama
# --------------------------------------------------

OLLAMA_URL = "http://127.0.0.1:11434"

try:
    requests.get(OLLAMA_URL + "/api/tags", timeout=3).raise_for_status()
    print("Ollama is already running.")
except requests.RequestException:
    ollama_log = open("/tmp/ollama.log", "w")
    ollama_process = subprocess.Popen(
        ["ollama", "serve"],
        stdout=ollama_log,
        stderr=subprocess.STDOUT,
        start_new_session=True
    )

    for _ in range(60):
        try:
            requests.get(OLLAMA_URL + "/api/tags", timeout=2).raise_for_status()
            break
        except requests.RequestException:
            time.sleep(2)
    else:
        raise RuntimeError("Ollama failed to start. Check /tmp/ollama.log")

print("Ollama server ready.")

# --------------------------------------------------
# 4. Download Qwen3-8B only if missing
# --------------------------------------------------

models = requests.get(
    OLLAMA_URL + "/api/tags", timeout=10
).json()["models"]

model_names = [m["name"] for m in models]

if "qwen3:8b" not in model_names:
    print("Downloading Qwen3-8B. This may take a while...")
    subprocess.run(["ollama", "pull", "qwen3:8b"], check=True)
else:
    print("Qwen3-8B is already downloaded.")

# --------------------------------------------------
# 5. Create authenticated API
# --------------------------------------------------

API_TOKEN = secrets.token_urlsafe(32)

app = FastAPI()

class GenerateRequest(BaseModel):
    prompt: str
    think: bool = False

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/generate")
def generate(
    request: GenerateRequest,
    authorization: str = Header(default="")
):
    if not secrets.compare_digest(
        authorization, f"Bearer {API_TOKEN}"
    ):
        raise HTTPException(status_code=401, detail="Unauthorized")

    try:
        result = requests.post(
            OLLAMA_URL + "/api/generate",
            json={
                "model": "qwen3:8b",
                "prompt": request.prompt,
                "stream": False,
                "think": request.think,
                "format": "json",
                "options": {"temperature": 0.1},
                "keep_alive": "5m"
            },
            timeout=300
        )
        result.raise_for_status()
        return {"response": result.json().get("response", "")}

    except requests.RequestException:
        raise HTTPException(
            status_code=502,
            detail="Ollama request failed"
        )

# --------------------------------------------------
# 6. Start FastAPI
# --------------------------------------------------

api_server = uvicorn.Server(
    uvicorn.Config(
        app,
        host="127.0.0.1",
        port=8000,
        log_level="error"
    )
)

api_thread = threading.Thread(target=api_server.run, daemon=True)
api_thread.start()

for _ in range(30):
    try:
        requests.get(
            "http://127.0.0.1:8000/health", timeout=2
        ).raise_for_status()
        break
    except requests.RequestException:
        time.sleep(1)
else:
    raise RuntimeError("FastAPI failed to start.")

print("Authenticated API ready.")

# --------------------------------------------------
# 7. Start Cloudflare Tunnel
# --------------------------------------------------

tunnel_log = open("/tmp/cloudflared.log", "w")

tunnel_process = subprocess.Popen(
    [
        "/usr/local/bin/cloudflared",
        "tunnel",
        "--url", "http://127.0.0.1:8000",
        "--no-autoupdate"
    ],
    stdout=tunnel_log,
    stderr=subprocess.STDOUT,
    start_new_session=True
)

tunnel_url = None

for _ in range(60):
    if tunnel_process.poll() is not None:
        raise RuntimeError(
            "Cloudflare Tunnel exited. Check /tmp/cloudflared.log"
        )

    with open("/tmp/cloudflared.log", "r") as f:
        logs = f.read()

    match = re.search(
        r"https://[a-zA-Z0-9-]+\.trycloudflare\.com",
        logs
    )

    if match:
        tunnel_url = match.group(0)
        break

    time.sleep(2)

if not tunnel_url:
    raise RuntimeError(
        "Tunnel URL not found. Check /tmp/cloudflared.log"
    )

print("Tunnel URL obtained. Waiting 10 seconds before checking...")
time.sleep(10)

# --------------------------------------------------
# 8. Retry health check after waiting
# --------------------------------------------------

health_response = None

for attempt in range(1, 31):
    try:
        health_response = requests.get(
            tunnel_url + "/health",
            timeout=10
        )
        health_response.raise_for_status()

        if health_response.json().get("status") == "ok":
            break

    except requests.RequestException as e:
        print(f"Health check {attempt}/30 failed: {e}")

    time.sleep(2)

if health_response is None or health_response.status_code != 200:
    raise RuntimeError(
        "Tunnel health check failed. Check /tmp/cloudflared.log"
    )

# --------------------------------------------------
# 9. Display connection details
# --------------------------------------------------

print("\nQwen API is ready!")
print("API URL:", tunnel_url)
print("API TOKEN:", API_TOKEN)
print("Health check:", health_response.json())
print("\nKeep this Kaggle session running while using VS Code.")
