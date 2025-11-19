import time
import torch
from TTS.api import TTS
import concurrent.futures

def load_model():
    print(f"CUDA Available: {torch.cuda.is_available()}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Target Device: {device}")
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=(device=="cuda"))
    tts.to(device)
    return tts

def run_inference(tts):
    print("Running inference in thread...")
    start = time.time()
    text = "Bonjour! Je suis une intelligence artificielle capable de parler. Ceci est un test de threading."
    speaker_wav = "data/refvoice/inessas.wav"
    language = "fr"
    
    # Use a dummy file to avoid IO noise, or just overwrite
    tts.tts_to_file(text=text, file_path="thread_output.wav", speaker_wav=speaker_wav, language=language)
    duration = time.time() - start
    print(f"Inference finished in {duration:.4f}s")
    return duration

if __name__ == "__main__":
    # Main thread load
    tts_model = load_model()
    
    # Warmup in main thread
    print("Warmup (Main Thread)...")
    run_inference(tts_model)
    
    # Threaded execution
    print("Testing ThreadPoolExecutor...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(run_inference, tts_model)
        future.result()

