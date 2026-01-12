"""
Test WebSocket TTS using aiohttp with latency measurements
"""

import asyncio
import json
import wave
import time
import numpy as np
import aiohttp


async def test_tts_with_aiohttp(url, text, output_file="output.wav"):
    """
    Test WebSocket TTS endpoint using aiohttp

    Args:
        url: WebSocket URL (wss://...)
        text: Text to synthesize
        output_file: Output WAV file
    """

    print("=" * 60)
    print("🧪 Testing Chatterbox TTS WebSocket (aiohttp)")
    print("=" * 60)
    print(f"📡 URL: {url}")
    print(f"💬 Text: {text}")
    print("=" * 60)

    audio_chunks = []
    chunk_count = 0

    # Latency tracking
    request_time = None
    first_chunk_time = None
    last_chunk_time = None

    try:
        # Create aiohttp session
        async with aiohttp.ClientSession() as session:
            print("\n🔌 Connecting to WebSocket...")

            # Connect to WebSocket
            async with session.ws_connect(url) as ws:
                print("✅ Connected!")

                # Send request
                request = {"text": text, "sample_rate": 16000}

                print("\n📤 Sending request...")
                request_time = time.time()  # Start timer
                await ws.send_str(json.dumps(request))
                print("✅ Request sent!")

                print("\n📥 Receiving audio chunks...")

                # Receive messages
                async for msg in ws:
                    if msg.type == aiohttp.WSMsgType.BINARY:
                        # Audio chunk (bytes)
                        chunk_count += 1
                        chunk_size = len(msg.data)
                        audio_chunks.append(msg.data)

                        # Track first chunk (TTFB)
                        if first_chunk_time is None:
                            first_chunk_time = time.time()

                        # Track last chunk
                        last_chunk_time = time.time()

                        # Calculate duration
                        samples = chunk_size // 2
                        duration_ms = (samples / 16000) * 1000

                        print(
                            f"  📦 Chunk {chunk_count}: {chunk_size:,} bytes ({duration_ms:.0f}ms)"
                        )

                    elif msg.type == aiohttp.WSMsgType.TEXT:
                        # JSON status message
                        try:
                            status = json.loads(msg.data)

                            if "error" in status:
                                print(f"\n❌ Error: {status['error']}")
                                return

                            if status.get("status") == "started":
                                print("\n🎤 TTS generation started...")

                            elif status.get("status") == "complete":
                                print("\n✅ TTS complete!")
                                break

                        except json.JSONDecodeError:
                            print(f"⚠️  Invalid JSON: {msg.data}")

                    elif msg.type == aiohttp.WSMsgType.ERROR:
                        print(f"\n❌ WebSocket error: {ws.exception()}")
                        return

                    elif msg.type == aiohttp.WSMsgType.CLOSED:
                        print("\n🔌 WebSocket closed")
                        break

        # Save audio
        if not audio_chunks:
            print("\n❌ No audio received!")
            return

        # Calculate latency metrics
        print("\n⏱️  Latency Metrics:")
        if request_time and first_chunk_time:
            ttfb = (first_chunk_time - request_time) * 1000
            print(f"   TTFB (Time to First Byte): {ttfb:.0f}ms")

        if request_time and last_chunk_time:
            total_time = (last_chunk_time - request_time) * 1000
            print(f"   Total Processing Time: {total_time:.0f}ms")

        print("\n📊 Audio Stats:")
        print(f"   Total chunks: {chunk_count}")

        # Combine chunks
        all_audio_bytes = b"".join(audio_chunks)
        audio_array = np.frombuffer(all_audio_bytes, dtype=np.int16)

        duration = len(audio_array) / 16000
        print(f"   Samples: {len(audio_array):,}")
        print(f"   Duration: {duration:.2f} seconds")

        # Realtime factor
        if request_time and last_chunk_time:
            rtf = (last_chunk_time - request_time) / duration
            print(f"   Realtime Factor: {rtf:.2f}x")

        # Save WAV
        print(f"\n💾 Saving to {output_file}...")
        with wave.open(output_file, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(16000)
            wav_file.writeframes(all_audio_bytes)

        print(f"✅ Saved! File size: {len(all_audio_bytes):,} bytes")
        print(f"\n▶️  Play with: ffplay {output_file}")

    except aiohttp.ClientError as e:
        print(f"\n❌ Connection error: {e}")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()


# Configuration
WEBSOCKET_URL = "wss://benhima-mohamed-amine--chatterbox-tts-websocket-websocket-app.modal.run/ws/tts"
TEST_TEXT = "Hello! This is a test of the Chatterbox text to speech system."
OUTPUT_FILE = "test1_output.wav"

# Run
if __name__ == "__main__":
    asyncio.run(
        test_tts_with_aiohttp(
            url=WEBSOCKET_URL, text=TEST_TEXT, output_file=OUTPUT_FILE
        )
    )
