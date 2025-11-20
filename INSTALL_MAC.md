# Installation sur Mac (Apple Silicon)

Guide rapide pour installer et configurer l'application sur Mac avec support Metal (MPS).

## Prérequis

- macOS 12.3 ou plus récent (pour le support Metal)
- Mac avec puce Apple Silicon (M1, M2, M3, etc.)
- Python 3.9 ou plus récent
- Homebrew (recommandé pour installer ffmpeg)

## Installation

### 1. Cloner le repository (si ce n'est pas déjà fait)

```bash
cd /Users/ggagnon/PythonProjects/GitHub/realtime-avatar
```

### 2. Créer un environnement virtuel

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Installer PyTorch avec support Metal

PyTorch détecte automatiquement Mac Silicon et inclut le support Metal (MPS) :

```bash
pip install --upgrade pip
pip install torch torchvision torchaudio
```

### 4. Installer les autres dépendances

```bash
pip install -r requirements.txt
```

### 5. Installer ffmpeg (pour le traitement audio)

```bash
brew install ffmpeg
```

### 6. Vérifier l'installation

Vérifiez que Metal est disponible :

```bash
python check_metal.py
```

Vous devriez voir :
```
Metal (MPS) available: True
✅ Metal Performance Shaders (MPS) is ready to use!
✅ XTTS will use Apple Silicon GPU acceleration
```

## Configuration

### Créer un fichier `.env` (optionnel)

```bash
cp .env.example .env  # Si un fichier exemple existe
# ou créez un nouveau fichier .env
```

Exemple de configuration pour Mac :

```env
AVATAR_LMSTUDIO__ENDPOINT=http://127.0.0.1:1234/v1/chat/completions
AVATAR_LMSTUDIO__MODEL=mistralai/Mistral-7B-Instruct-v0.3
AVATAR_XTTS__USE_GPU=True
AVATAR_XTTS__SPEAKER_WAV=/path/to/your/voice_reference.wav
AVATAR_AUDIO__DURATION_SECONDS=6.0
```

**Note** : Avec `USE_GPU=True`, l'application utilisera automatiquement Metal (MPS) sur Mac Silicon.

## Lancer l'application

```bash
# Activer l'environnement virtuel si ce n'est pas déjà fait
source .venv/bin/activate

# Lancer le serveur
uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
```

## Dépannage

### Metal n'est pas disponible

Si `check_metal.py` indique que Metal n'est pas disponible :

1. Vérifiez que vous êtes sur un Mac avec Apple Silicon (pas Intel)
2. Vérifiez que macOS est en version 12.3 ou plus récent
3. Réinstallez PyTorch : `pip install --upgrade torch torchvision torchaudio`

### Erreurs d'import

Si vous avez des erreurs d'import, assurez-vous que l'environnement virtuel est activé :

```bash
source .venv/bin/activate
```

### Problèmes avec ffmpeg

Si vous avez des erreurs liées à ffmpeg :

```bash
brew install ffmpeg
```

Ou installez ffmpeg via conda si vous utilisez conda :

```bash
conda install -c conda-forge ffmpeg
```

## Notes importantes

- **Whisper** : faster-whisper ne supporte pas MPS directement, donc Whisper utilisera le CPU. C'est normal et reste performant avec le type de calcul `int8`.
- **XTTS** : Utilisera automatiquement Metal (MPS) pour l'accélération GPU, offrant des performances similaires à CUDA.
- **LM Studio** : Doit être lancé séparément avant de démarrer l'application.

