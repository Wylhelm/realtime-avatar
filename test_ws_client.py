import asyncio
import websockets
import json
import base64
import numpy as np
import soundfile as sf

async def test_ws():
    uri = "ws://127.0.0.1:8001/ws/converse"
    print(f"Connecting to {uri}...")
    async with websockets.connect(uri) as websocket:
        print("Connected!")
        
        text = "Bonjour! Ceci est un test de streaming WebSocket."
        print(f"Sending: {text}")
        await websocket.send(json.dumps({"text": text}))
        
        full_audio = []
        
        while True:
            response = await websocket.recv()
            data = json.loads(response)
            
            msg_type = data.get("type")
            
            if msg_type == "info":
                print(f"INFO: {data.get('content')}")
            elif msg_type == "text_delta":
                print(f"LLM: {data.get('content')}", end="", flush=True)
            elif msg_type == "audio_delta":
                print(".", end="", flush=True)
                b64 = data.get("data")
                if b64:
                    audio_bytes = base64.b64decode(b64)
                    # Convert back to numpy (float32)
                    audio_chunk = np.frombuffer(audio_bytes, dtype=np.float32)
                    full_audio.append(audio_chunk)
            elif msg_type == "done":
                print("\nDone!")
                break
            elif msg_type == "error":
                print(f"ERROR: {data.get('content')}")
                break
        
        if full_audio:
            print("Saving audio...")
            wav = np.concatenate(full_audio)
            sf.write("ws_output.wav", wav, 24000)
            print(f"Saved ws_output.wav ({len(wav)/24000:.2f}s)")

if __name__ == "__main__":
    try:
        asyncio.run(test_ws())
    except KeyboardInterrupt:
        pass

