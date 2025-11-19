import time
import torch
from TTS.api import TTS

def benchmark():
    print(f"CUDA Available: {torch.cuda.is_available()}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Target Device: {device}")

    print("Loading XTTS...")
    start_load = time.time()
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=(device=="cuda"))
    tts.to(device)
    print(f"Load time: {time.time() - start_load:.2f}s")

    text = "Bonjour! Je suis une intelligence artificielle capable de parler."
    speaker_wav = "data/refvoice/inessas.wav"
    language = "fr"

    print("Warming up...")
    # Warmup
    tts.tts_to_file(text=text, file_path="warmup.wav", speaker_wav=speaker_wav, language=language)
    
    print("Benchmarking...")
    start_infer = time.time()
    tts.tts_to_file(text=text, file_path="bench_output.wav", speaker_wav=speaker_wav, language=language)
    duration = time.time() - start_infer
    
    print(f"Inference time: {duration:.4f}s")
    
    # Get audio duration to calc RTF (approximate)
    import soundfile as sf
    f = sf.SoundFile("bench_output.wav")
    audio_len = len(f) / f.samplerate
    print(f"Audio duration: {audio_len:.4f}s")
    print(f"RTF: {duration / audio_len:.4f}")

if __name__ == "__main__":
    benchmark()

