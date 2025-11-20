# Realtime Avatar API

Service FastAPI qui orchestre la chaîne complète `micro → Whisper → LM Studio → XTTSv2` pour piloter un avatar Audio2Face / Unreal Engine.

## Fonctionnalités

- Capture micro (sounddevice) en `.wav`
- ASR avec `openai-whisper` (modèle `medium` par défaut)
- Dialogue via LM Studio (API OpenAI-compatible)
- Synthèse vocale XTTSv2 (`TTS` de Coqui) et notification à Unreal avec le chemin du fichier généré
- Réponses HTTP prêtes à être consommées depuis Blueprint (`wav_path`, `text_response`, `latency_ms`, etc.)

## Installation

### Sur Mac (Apple Silicon)

```bash
cd realtime-avatar
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Installer PyTorch avec support Metal (MPS)
# PyTorch détecte automatiquement Mac Silicon et inclut le support Metal
pip install torch torchvision torchaudio

# Installer les autres dépendances
pip install -r requirements.txt
```

**Vérifier le support Metal** :
```bash
python check_metal.py
```

L'application utilisera automatiquement **Metal (MPS)** pour accélérer XTTS sur Mac Silicon. Whisper utilisera le CPU (faster-whisper ne supporte pas MPS directement, mais reste rapide avec int8).

### Sur Linux/Windows

```bash
cd realtime-avatar
python -m venv .venv
.venv\Scripts\activate          # PowerShell (Windows)
# ou
source .venv/bin/activate      # Linux/Mac
pip install -r requirements.txt
```

Installer les dépendances système nécessaires à Whisper/XTTS (CUDA, ffmpeg, etc.).

## Configuration

Toutes les variables peuvent être surchargées via `.env` (préfixe `AVATAR_`). Exemple :

```env
AVATAR_LMSTUDIO__MODEL=mistralai/Mistral-7B-Instruct-v0.3
AVATAR_LMSTUDIO__ENDPOINT=http://127.0.0.1:1234/v1/chat/completions
AVATAR_AUDIO__DURATION_SECONDS=6.0
AVATAR_XTTS__SPEAKER_WAV=C:/Data/voice_reference.wav
AVATAR_XTTS__USE_GPU=True
# Sur Mac Silicon, USE_GPU=True utilisera automatiquement Metal (MPS)
# Sur Linux/Windows avec CUDA, cela utilisera CUDA
```

> ℹ️ Les noms imbriqués utilisent deux underscores `__` (convention Pydantic).  
> Pour compatibilité avec d'anciens `.env`, les variantes sans double underscore (`AVATAR_LMSTUDIO_MODEL`, etc.) restent lues si présentes.

Le service enregistre les wav entrants/sortants dans `data/input` et `data/output`. Les fichiers sont écrasés à chaque nouvelle requête (`user.wav` et `reply.wav`) pour éviter l'accumulation de fichiers.

## Lancement

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
```

Endpoints principaux :

- `GET /health` → statut + modèles chargés (JSON)
- `POST /converse` → lance la pipeline et renvoie le chemin du fichier WAV en texte brut

## Exemple de requête

L'endpoint `/converse` ne prend aucun paramètre. Il enregistre automatiquement l'audio du microphone, le transcrit, génère une réponse via LM Studio, et synthétise la voix avec XTTS.

```bash
# Avec curl (PowerShell)
curl -X POST http://127.0.0.1:8001/converse

# Avec curl (bash)
curl -X POST http://127.0.0.1:8001/converse
```

Réponse (texte brut, pas JSON) :

```
C:\Users\Guillaume\Python Projects\GitHub\realtime-avatar\data\output\reply.wav
```

## Tester l'API

### Méthode 1 : Script de test simple

```bash
python test_api_simple.py
```

### Méthode 2 : Avec curl

```bash
# Test health
curl http://127.0.0.1:8001/health

# Test converse (enregistre depuis le micro)
curl -X POST http://127.0.0.1:8001/converse
```

### Méthode 3 : Avec Python requests

```python
import requests

# Test health
response = requests.get("http://127.0.0.1:8001/health")
print(response.json())

# Test converse
response = requests.post("http://127.0.0.1:8001/converse", timeout=120)
wav_path = response.text.strip()  # Plain text, not JSON
print(f"WAV file: {wav_path}")
```

## Intégration Unreal

1. Dans Blueprint, faire un `HTTP POST` vers `http://127.0.0.1:8001/converse`.
2. À la réception, la réponse est du texte brut contenant le chemin complet du fichier WAV (ex: `C:\...\data\output\reply.wav`).
3. Utiliser directement ce chemin pour appeler `AnimateCharacterFromWavFileAsync(wav_path)` (Audio2Face / MetaHuman).

**Note** : La réponse est en texte brut (pas JSON), donc pas besoin de parser un objet JSON.

## Tests End-to-End

Avant de connecter l'application à Unreal, vous pouvez tester la pipeline complète avec le script `test_e2e.py` :

```bash
# 1. Démarrer le serveur dans un terminal
uvicorn app.main:app --reload --host 127.0.0.1 --port 8001

# 2. Dans un autre terminal, lancer les tests
python test_e2e.py
```

Le script effectue automatiquement :

1. **Test de santé** : Vérifie que le serveur est accessible et affiche les modèles configurés
2. **Test avec texte simulé** : Teste la pipeline complète (LM Studio → XTTS) en bypassant le micro et Whisper
3. **Test avec enregistrement réel** (optionnel) : Teste la pipeline complète avec capture micro → Whisper → LM Studio → XTTS

Le script valide :
- ✅ Accessibilité du serveur
- ✅ Génération du fichier WAV
- ✅ Réponse LLM non vide
- ✅ Préservation du texte utilisateur
- ✅ Mesure de latence

Vous pouvez également spécifier une URL personnalisée :
```bash
python test_e2e.py http://127.0.0.1:8000
```

## Optimisations de performance

- **Préchargement des modèles** : Les modèles Whisper et XTTS sont chargés au démarrage du serveur (via l'event handler `startup`), évitant ainsi le délai de chargement lors de la première requête.
- **Précalcul de l'embedding vocal** : L'embedding de la voix de référence (speaker embedding) est précalculé une seule fois au démarrage et réutilisé pour toutes les synthèses vocales, évitant le recalcul coûteux à chaque requête (gain de plusieurs secondes par requête).
- **Session HTTP réutilisable** : Les requêtes vers LM Studio utilisent une session HTTP persistante pour bénéficier du pooling de connexions et réduire la latence.
- **Cache des modèles** : Les modèles chargés restent en mémoire entre les requêtes grâce à un cache manuel.
- **Support Metal (Mac Silicon)** : Sur Mac avec Apple Silicon, XTTS utilise automatiquement Metal (MPS) pour l'accélération GPU, offrant des performances similaires à CUDA.

## Notes

- `skip_recording` + `user_text_override` dans la requête permettent de tester sans micro.
- Vérifie que LM Studio et XTTS tournent **avant** d'appeler `/converse` pour éviter les timeouts.
- Les modèles Whisper/XTTS sont préchargés au démarrage du serveur pour des performances optimales dès la première requête.

