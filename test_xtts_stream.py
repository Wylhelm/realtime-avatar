import time
import torch
from TTS.api import TTS
import soundfile as sf
import numpy as np

def test_streaming():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print("Loading XTTS...")
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=(device=="cuda"))
    tts.to(device)
    
    # Dig into the internal model
    model = tts.synthesizer.tts_model
    
    speaker_wav = "data/refvoice/inessas.wav"
    language = "fr"
    text = "Ceci est un test de génération en continu. Nous allons voir si cela réduit la latence."

    print("Computing latents...")
    gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(audio_path=speaker_wav)

    print("Starting stream...")
    start_time = time.time()
    first_chunk_time = None
    
    chunks = model.inference_stream(
        text,
        language,
        gpt_cond_latent,
        speaker_embedding
    )
    
    full_audio = []
    
    for i, chunk in enumerate(chunks):
        if i == 0:
            first_chunk_time = time.time()
            print(f"Time to first chunk: {first_chunk_time - start_time:.4f}s")
        
        # chunk is a tensor or numpy array?
        if isinstance(chunk, torch.Tensor):
            chunk = chunk.cpu().numpy()
        
        full_audio.append(chunk)
        # print(f"Received chunk {i}, shape {chunk.shape}")

    total_time = time.time() - start_time
    print(f"Total streaming time: {total_time:.4f}s")
    
    # Stitch and save
    wav = np.concatenate(full_audio)
    sf.write("stream_output.wav", wav, 24000)
    print("Saved stream_output.wav")

if __name__ == "__main__":
    test_streaming()

