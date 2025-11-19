"""Simple script to test the API output - returns plain text wav path."""

import sys
from pathlib import Path

import requests


def test_api(base_url: str = "http://127.0.0.1:8001"):
    """Test the /converse endpoint and verify it returns a plain text wav path."""
    
    print(f"Testing API at: {base_url}")
    print("-" * 60)
    
    # Test 1: Health check
    print("\n1. Testing /health endpoint...")
    try:
        response = requests.get(f"{base_url}/health", timeout=5.0)
        response.raise_for_status()
        data = response.json()
        print(f"   ✓ Server is running")
        print(f"   - Whisper model: {data.get('whisper_model')}")
        print(f"   - LM model: {data.get('lm_model')}")
    except requests.exceptions.ConnectionError:
        print(f"   ✗ Cannot connect to server at {base_url}")
        print(f"   Make sure the server is running:")
        print(f"   uvicorn app.main:app --reload --host 127.0.0.1 --port 8001")
        return False
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return False
    
    # Test 2: Converse endpoint
    print("\n2. Testing /converse endpoint...")
    print("   This will record audio from your microphone...")
    print("   (Make sure you have a microphone connected)")
    
    try:
        response = requests.post(
            f"{base_url}/converse",
            timeout=120.0,  # Allow time for recording + processing
        )
        response.raise_for_status()
        
        # The API returns plain text (not JSON)
        wav_path = response.text.strip()
        
        print(f"\n   ✓ Response received (status: {response.status_code})")
        print(f"   ✓ Content-Type: {response.headers.get('content-type')}")
        print(f"   ✓ WAV path: {wav_path}")
        
        # Verify the file exists
        wav_file = Path(wav_path)
        if wav_file.exists():
            file_size = wav_file.stat().st_size
            print(f"   ✓ File exists: {file_size:,} bytes")
            print(f"   ✓ Full path: {wav_file.resolve()}")
            
            # Verify it's under data/output
            if "data/output" in str(wav_file.resolve()):
                print(f"   ✓ File is correctly located under data/output")
            else:
                print(f"   ⚠ Warning: File is not under data/output")
            
            return True
        else:
            print(f"   ✗ File does not exist: {wav_path}")
            return False
            
    except requests.exceptions.HTTPError as e:
        print(f"   ✗ HTTP Error {e.response.status_code}")
        try:
            error_detail = e.response.json().get("detail", e.response.text)
        except:
            error_detail = e.response.text
        print(f"   Error detail: {error_detail}")
        return False
    except requests.exceptions.Timeout:
        print(f"   ✗ Timeout - Server took too long to respond")
        print(f"   Make sure LM Studio and XTTS are running")
        return False
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return False


if __name__ == "__main__":
    base_url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8001"
    
    print("=" * 60)
    print("Simple API Test - Plain Text WAV Path Output")
    print("=" * 60)
    
    success = test_api(base_url)
    
    print("\n" + "=" * 60)
    if success:
        print("✓ All tests passed!")
        sys.exit(0)
    else:
        print("✗ Some tests failed")
        sys.exit(1)

