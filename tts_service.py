import modal

app = modal.App("chatterbox-tts-websocket")

# Volume for model caching
volume = modal.Volume.from_name("chatterbox-models", create_if_missing=True)
MODEL_CACHE_DIR = "/cache/models"

# Container image
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "chatterbox-tts", "numpy", "scipy", "fastapi", "aiohttp"
)


@app.cls(
    gpu="A10G",
    volumes={MODEL_CACHE_DIR: volume},
    scaledown_window=30,
    image=image,
    secrets=[modal.Secret.from_name("huggingface")],
    region="eu",
)
@modal.concurrent(max_inputs=30, target_inputs=20)
class ChatterboxTTS:
    @modal.enter()
    def load_model(self):
        """Load model at startup"""
        import os
        from chatterbox.tts_turbo import ChatterboxTurboTTS

        os.environ["HF_HOME"] = MODEL_CACHE_DIR
        os.environ["TORCH_HOME"] = MODEL_CACHE_DIR

        print("🔄 Loading Chatterbox model...")
        self.model = ChatterboxTurboTTS.from_pretrained(device="cuda")

        # Warmup
        _ = self.model.generate("warmup")

        volume.commit()
        print("✅ Model loaded and ready!")

    @modal.method()
    def generate_pcm_chunks(self, text: str, sample_rate: int = 16000):
        """Generate audio with scipy resampling"""
        import numpy as np
        from scipy import signal

        # Generate audio at native rate (24kHz)
        audio = self.model.generate(text)  # Shape: [1, samples]

        # Convert to numpy
        audio_np = audio.squeeze().cpu().numpy()

        # Resample using scipy (if needed)
        if sample_rate != self.model.sr:
            # Calculate number of output samples
            num_samples = int(len(audio_np) * sample_rate / self.model.sr)

            # Resample using scipy
            audio_np = signal.resample(audio_np, num_samples)

        # Normalize to int16
        audio_int16 = (audio_np * 32767).astype(np.int16)
        audio_bytes = audio_int16.tobytes()

        # Yield chunks
        CHUNK_SIZE = 3200
        for i in range(0, len(audio_bytes), CHUNK_SIZE):
            yield audio_bytes[i : i + CHUNK_SIZE]


# WebSocket FastAPI app
@app.function(
    image=image,
    region="eu",
)
@modal.asgi_app()
def websocket_app():
    """
    FastAPI app with WebSocket endpoint
    Compatible with Pipecat's WebSocket TTS pattern
    """
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    import json

    web_app = FastAPI(title="Chatterbox TTS WebSocket")

    @web_app.get("/health")
    async def health():
        """Health check endpoint"""
        return {"status": "healthy", "model": "chatterbox-turbo"}

    @web_app.websocket("/ws/tts")
    async def tts_websocket(websocket: WebSocket):
        """
        WebSocket TTS endpoint

        Protocol:
        1. Client sends: {"text": "your text here", "sample_rate": 16000}
        2. Server sends: Raw PCM audio chunks (bytes)
        3. Server sends: {"status": "complete"} when done
        """
        await websocket.accept()
        print("✅ WebSocket client connected")

        model = ChatterboxTTS()

        try:
            while True:
                # Receive text from client
                data = await websocket.receive_text()

                try:
                    message = json.loads(data)
                    text = message.get("text", "")
                    sample_rate = message.get("sample_rate", 16000)

                    if not text:
                        await websocket.send_json({"error": "No text provided"})
                        continue

                    print(f"🎤 Generating TTS for: '{text}' at {sample_rate}Hz")

                    # Send status: started
                    await websocket.send_json(
                        {"status": "started", "text": text, "sample_rate": sample_rate}
                    )

                    # Generate and stream audio chunks
                    chunk_count = 0
                    for chunk in model.generate_pcm_chunks.remote_gen(
                        text, sample_rate=sample_rate
                    ):
                        # Send raw PCM bytes
                        await websocket.send_bytes(chunk)
                        chunk_count += 1

                    # Send completion status
                    await websocket.send_json(
                        {"status": "complete", "chunks_sent": chunk_count}
                    )

                    print(f"✅ Sent {chunk_count} audio chunks")

                except json.JSONDecodeError:
                    await websocket.send_json({"error": "Invalid JSON"})

        except WebSocketDisconnect:
            print("❌ WebSocket client disconnected")
        except Exception as e:
            print(f"❌ WebSocket error: {e}")
            await websocket.send_json({"error": str(e)})
        finally:
            try:
                await websocket.close()
            except Exception:
                pass

    return web_app


@app.local_entrypoint()
async def test_websocket():
    """
    Test the WebSocket endpoint using aiohttp
    Run: modal run modal_ws.py
    """
    import aiohttp
    import json

    url = "wss://benhima-mohamed-amine--chatterbox-tts-websocket-websocket-app.modal.run/ws/tts"
    print(f"Connecting to: {url}")

    async with aiohttp.ClientSession() as session:
        async with session.ws_connect(url) as ws:
            # Send text
            await ws.send_str(
                json.dumps(
                    {
                        "text": "Hello, this is a test of the WebSocket TTS!",
                        "sample_rate": 16000,
                    }
                )
            )

            audio_chunks = []

            # Receive response
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.BINARY:
                    # Audio chunk
                    audio_chunks.append(msg.data)
                    print(f"📦 Received audio chunk: {len(msg.data)} bytes")

                elif msg.type == aiohttp.WSMsgType.TEXT:
                    # JSON status message
                    status = json.loads(msg.data)
                    print(f"📊 Status: {status}")

                    if status.get("status") == "complete":
                        break

            # Save audio to file for testing
            if audio_chunks:
                import wave
                import numpy as np

                # Combine all chunks
                all_audio = b"".join(audio_chunks)
                audio_array = np.frombuffer(all_audio, dtype=np.int16)

                # Save as WAV
                with wave.open("test_output.wav", "wb") as wav_file:
                    wav_file.setnchannels(1)  # Mono
                    wav_file.setsampwidth(2)  # 16-bit
                    wav_file.setframerate(16000)
                    wav_file.writeframes(all_audio)

                print(f"✅ Saved {len(audio_array)} samples to test_output.wav")
