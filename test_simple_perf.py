# Fix encoding for Windows console
import sys
import io

# Force utf-8 for stdout/stderr if not already
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

import time
import requests
import argparse
from pathlib import Path
import json

def test_health(base_url):
    print(f"Testing Health ({base_url}/health)...")
    try:
        response = requests.get(f"{base_url}/health")
        response.raise_for_status()
        print(f"✅ OK: {response.json()}")
        return True
    except Exception as e:
        print(f"❌ Failed: {e}")
        return False

def test_converse(base_url):
    print(f"\nTesting Converse ({base_url}/converse)...")
    print("Note: This will record from your microphone for 6 seconds.")
    print("Speak something in French!")
    
    try:
        start = time.time()
        response = requests.post(f"{base_url}/converse", timeout=60)
        response.raise_for_status()
        duration = time.time() - start
        
        wav_path = response.text.strip()
        print(f"✅ Success in {duration:.2f}s")
        print(f"   File path: {wav_path}")
        return True
    except Exception as e:
        print(f"❌ Failed: {e}")
        return False

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("url", nargs="?", default="http://127.0.0.1:8001")
    args = parser.parse_args()
    
    if test_health(args.url):
        test_converse(args.url)

