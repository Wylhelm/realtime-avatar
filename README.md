# Realtime Avatar API

Service FastAPI qui orchestre la chaîne complète `micro → OpenAI Whisper → OpenAI LLM → ElevenLabs TTS` pour piloter un avatar Audio2Face / Unreal Engine.

## Fonctionnalités

- Capture micro (sounddevice) en `.wav`
- ASR avec **OpenAI Whisper API** (reconnaissance vocale cloud)
- Dialogue via **OpenAI GPT** (modèles rapides : gpt-4o-mini, gpt-3.5-turbo)
- Synthèse vocale **ElevenLabs TTS** (synthèse vocale cloud de haute qualité)
- Réponses HTTP prêtes à être consommées depuis Blueprint (`wav_path`, `text_response`, `latency_ms`, etc.)

> 🚀 **Version Cloud** : Tous les services utilisent des APIs cloud. Aucun modèle local ni GPU requis !

## Installation

```bash
cd realtime-avatar
conda activate realtime-avatar  # ou votre environnement Python
pip install -r requirements.txt
```

> ⚡ **Note** : Aucune dépendance système lourde requise (CUDA, ffmpeg, etc.) - tout fonctionne via APIs cloud !

## Configuration

1. **Copiez le fichier d'exemple** :
   ```bash
   cp env_example.txt .env
   ```

2. **Configurez vos clés API** dans `.env` :
   ```env
   # OpenAI (pour Whisper et LLM)
   AVATAR_OPENAI_WHISPER__API_KEY=sk-your-openai-api-key-here
   AVATAR_OPENAI__API_KEY=sk-your-openai-api-key-here
   
   # ElevenLabs (pour TTS)
   AVATAR_ELEVENLABS__API_KEY=your-elevenlabs-api-key-here
   AVATAR_ELEVENLABS__VOICE_ID=your-voice-id-here
   
   # Audio
   AVATAR_AUDIO__DURATION_SECONDS=6.0
   ```

3. **Obtenez vos clés API** :
   - **OpenAI** : https://platform.openai.com/api-keys
   - **ElevenLabs** : https://elevenlabs.io/app/settings/api-keys
   - **Voice ID ElevenLabs** : https://elevenlabs.io/app/voices (cliquez sur une voix pour voir son ID)

> ℹ️ Les noms imbriqués utilisent deux underscores `__` (convention Pydantic).

Le service enregistre les wav entrants/sortants dans `data/input` et `data/output`. Les fichiers sont écrasés à chaque nouvelle requête (`user.wav` et `reply.wav`) pour éviter l'accumulation de fichiers.

## Lancement

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
```

Endpoints principaux :

- `GET /health` → statut + modèles chargés (JSON)
- `POST /converse` → lance la pipeline et renvoie le chemin du fichier WAV en texte brut

## Exemple de requête

L'endpoint `/converse` ne prend aucun paramètre. Il enregistre automatiquement l'audio du microphone, le transcrit avec OpenAI Whisper, génère une réponse via OpenAI GPT, et synthétise la voix avec ElevenLabs TTS.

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
2. **Test avec texte simulé** : Teste la pipeline complète (OpenAI LLM → ElevenLabs TTS) en bypassant le micro et Whisper
3. **Test avec enregistrement réel** (optionnel) : Teste la pipeline complète avec capture micro → OpenAI Whisper → OpenAI LLM → ElevenLabs TTS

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

- **APIs cloud** : Tous les services utilisent des APIs cloud optimisées, généralement plus rapides que les modèles locaux
- **Pas de préchargement** : Aucun modèle à télécharger ou charger localement - démarrage instantané
- **Session HTTP réutilisable** : Les requêtes vers ElevenLabs utilisent une session HTTP persistante pour bénéficier du pooling de connexions
- **Streaming** : Le LLM et le TTS utilisent le streaming pour réduire la latence perçue
- **Modèles rapides** : Utilisation de modèles optimisés pour la vitesse (gpt-4o-mini, eleven_turbo_v2_5)

## Avantages de la version cloud

✅ **Pas de GPU requis** - Fonctionne sur n'importe quel ordinateur  
✅ **Pas de téléchargement de modèles** - Démarrage instantané  
✅ **Mises à jour automatiques** - Toujours les dernières versions des modèles  
✅ **Meilleure qualité** - Accès aux modèles les plus avancés  
✅ **Scalabilité** - Pas de limitation matérielle locale  

## Notes

- Les clés API sont **obligatoires** - configurez-les dans votre fichier `.env`
- Le service vérifie la validité des clés API au démarrage
- Les voix ElevenLabs de la bibliothèque (premade voices) sont accessibles même si elles n'apparaissent pas dans la liste de vérification
- Consultez `env_example.txt` pour tous les paramètres de configuration disponibles

