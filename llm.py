"""
GPT-OSS 20B deployment with vLLM on Modal
Based on Modal's official examples + low-latency optimizations

Deploy: modal deploy llm_service.py
Test: modal run llm_service.py
"""

import json
from typing import Any
import aiohttp
import modal

# ============================================================================
# IMAGE & MODEL CONFIG
# ============================================================================

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(
        "vllm==0.13.0",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)

MODEL_NAME = "openai/gpt-oss-20b"
MODEL_REVISION = "d666cf3b67006cf8227666739edf25164aaffdeb"

# ============================================================================
# CACHING
# ============================================================================

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

# ============================================================================
# PERFORMANCE CONFIG
# ============================================================================

FAST_BOOT = False  # Set False for better inference (slower startup)
N_GPU = 1
MINUTES = 60
VLLM_PORT = 8000

# ============================================================================
# MODAL APP
# ============================================================================

app = modal.App("llm-service")


@app.function(
    image=vllm_image,
    gpu=f"H100:{N_GPU}",
    scaledown_window=30,
    timeout=10 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=10 * MINUTES)
def serve():
    import subprocess

    cmd = [
        "vllm",
        "serve",
        "--uvicorn-log-level=info",
        MODEL_NAME,
        "--revision",
        MODEL_REVISION,
        "--served-model-name",
        MODEL_NAME,
        "llm",
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--enforce-eager" if FAST_BOOT else "--no-enforce-eager",
        "--tensor-parallel-size",
        str(N_GPU),
        "--trust-remote-code",
    ]

    subprocess.Popen(" ".join(cmd), shell=True)


# ============================================================================
# TEST CLIENT
# ============================================================================


@app.local_entrypoint()
async def test(test_timeout=10 * MINUTES, content=None):
    url = serve.web_url

    messages = [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": content or "What is vLLM?"},
    ]

    async with aiohttp.ClientSession(base_url=url) as session:
        # Health check
        async with session.get("/health", timeout=test_timeout - 1 * MINUTES) as resp:
            assert resp.status == 200, "Health check failed"
        print(f"✅ Server healthy at {url}\n")

        # Send request
        await _send_request(session, "llm", messages)


async def _send_request(session: aiohttp.ClientSession, model: str, messages: list):
    payload: dict[str, Any] = {"messages": messages, "model": model, "stream": True}

    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}

    async with session.post(
        "/v1/chat/completions", json=payload, headers=headers, timeout=1 * MINUTES
    ) as resp:
        async for raw in resp.content:
            resp.raise_for_status()
            line = raw.decode().strip()

            if not line or line == "data: [DONE]":
                continue
            if line.startswith("data: "):
                line = line[6:]

            chunk = json.loads(line)
            print(chunk["choices"][0]["delta"].get("content", ""), end="")
    print()
