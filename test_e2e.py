"""Script de test end-to-end pour valider la pipeline complète avant intégration Unreal."""

import json
import sys
import time
from pathlib import Path

import requests


class Colors:
    """Codes ANSI pour l'affichage coloré dans le terminal."""
    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    RESET = "\033[0m"
    BOLD = "\033[1m"


def print_success(msg: str) -> None:
    """Affiche un message de succès."""
    print(f"{Colors.GREEN}✓{Colors.RESET} {msg}")


def print_error(msg: str) -> None:
    """Affiche un message d'erreur."""
    print(f"{Colors.RED}✗{Colors.RESET} {msg}")


def print_info(msg: str) -> None:
    """Affiche un message d'information."""
    print(f"{Colors.BLUE}ℹ{Colors.RESET} {msg}")


def print_warning(msg: str) -> None:
    """Affiche un avertissement."""
    print(f"{Colors.YELLOW}⚠{Colors.RESET} {msg}")


def print_header(msg: str) -> None:
    """Affiche un en-tête de section."""
    print(f"\n{Colors.BOLD}{Colors.BLUE}{'='*60}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.BLUE}{msg}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.BLUE}{'='*60}{Colors.RESET}\n")


def test_health(base_url: str) -> bool:
    """Teste l'endpoint /health."""
    print_header("Test 1: Vérification du statut du serveur (/health)")
    
    try:
        response = requests.get(f"{base_url}/health", timeout=5.0)
        response.raise_for_status()
        data = response.json()
        
        print_success(f"Serveur accessible (status: {data.get('status')})")
        print_info(f"Modèle Whisper: {data.get('whisper_model')}")
        print_info(f"Modèle LM Studio: {data.get('lm_model')}")
        return True
    except requests.exceptions.ConnectionError:
        print_error("Impossible de se connecter au serveur.")
        print_warning("Assurez-vous que le serveur est démarré avec:")
        print_warning("  uvicorn app.main:app --reload --host 127.0.0.1 --port 8001")
        return False
    except Exception as e:
        print_error(f"Erreur lors du test /health: {e}")
        return False


def test_converse_with_override(base_url: str) -> bool:
    """Teste l'endpoint /converse avec user_text_override (bypass micro + Whisper)."""
    print_header("Test 2: Pipeline complète avec texte simulé (/converse)")
    
    test_cases = [
        {
            "name": "Question simple",
            "user_text": "Bonjour, comment vas-tu ?",
            "prompt": "Sois amical et concis.",
        },
        {
            "name": "Question complexe",
            "user_text": "Peux-tu me raconter une courte histoire sur un robot ?",
            "prompt": "Sois créatif et énergique.",
        },
    ]
    
    all_passed = True
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{Colors.BOLD}Test {i}: {test_case['name']}{Colors.RESET}")
        print_info(f"Texte utilisateur: \"{test_case['user_text']}\"")
        
        try:
            payload = {
                "skip_recording": True,
                "user_text_override": test_case["user_text"],
                "prompt": test_case.get("prompt"),
            }
            
            start_time = time.time()
            response = requests.post(
                f"{base_url}/converse",
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=120.0,
            )
            elapsed = time.time() - start_time
            
            response.raise_for_status()
            # L'API renvoie maintenant directement le chemin du fichier en texte brut
            wav_path = response.text.strip()
            
            # Vérifications
            checks_passed = 0
            total_checks = 1
            
            if wav_path:
                wav_file = Path(wav_path)
                if wav_file.exists():
                    file_size = wav_file.stat().st_size
                    print_success(f"Fichier WAV généré: {wav_path} ({file_size} bytes)")
                    checks_passed += 1
                else:
                    print_error(f"Fichier WAV introuvable: {wav_path}")
            else:
                print_error("Aucun chemin WAV dans la réponse")
            
            print_info(f"Temps client: {elapsed*1000:.0f}ms")
            
            if checks_passed == total_checks:
                print_success(f"✓ Tous les checks passés pour le test {i}")
            else:
                print_error(f"✗ {total_checks - checks_passed} check(s) échoué(s) pour le test {i}")
                all_passed = False
                    
        except requests.exceptions.HTTPError as e:
            error_detail = "Erreur inconnue"
            try:
                error_data = e.response.json()
                error_detail = error_data.get("detail", str(error_data))
            except (ValueError, KeyError):
                error_detail = e.response.text or str(e)
            
            print_error(f"Erreur HTTP {e.response.status_code}: {error_detail}")
            
            # Suggestions basées sur le type d'erreur
            if "LM Studio" in str(error_detail):
                print_warning("→ Vérifiez que LM Studio est démarré et accessible")
                print_warning("→ Vérifiez l'URL dans .env: AVATAR_LMSTUDIO__ENDPOINT")
                print_warning("→ Vérifiez que le modèle est chargé dans LM Studio")
            elif "XTTS" in str(error_detail) or "TTS" in str(error_detail):
                print_warning("→ Vérifiez que le modèle XTTS peut être chargé")
                print_warning("→ Vérifiez le chemin du fichier de référence vocale si configuré")
                print_warning("→ Vérifiez que CUDA est disponible si USE_CUDA=True")
            else:
                print_warning("→ Vérifiez les logs du serveur pour plus de détails")
            
            all_passed = False
        except requests.exceptions.Timeout:
            print_error("Timeout - Le serveur a pris trop de temps à répondre.")
            print_warning("Vérifiez que LM Studio et XTTS sont bien démarrés.")
            all_passed = False
        except Exception as e:
            print_error(f"Erreur inattendue: {e}")
            all_passed = False
    
    return all_passed


def test_converse_with_recording(base_url: str) -> bool:
    """Teste l'endpoint /converse avec enregistrement réel (optionnel)."""
    print_header("Test 3: Pipeline avec enregistrement micro (optionnel)")
    
    print_warning("Ce test nécessite un microphone et prendra quelques secondes.")
    response = input("Voulez-vous tester avec un enregistrement réel ? (o/N): ").strip().lower()
    
    if response not in ("o", "oui", "y", "yes"):
        print_info("Test d'enregistrement ignoré.")
        return True
    
    try:
        duration = float(input("Durée d'enregistrement en secondes (défaut: 5.0): ").strip() or "5.0")
        
        print_info(f"Enregistrement de {duration} secondes...")
        print_warning("Parlez maintenant dans le microphone !")
        
        payload = {
            "recording_seconds": duration,
            "skip_recording": False,
        }
        
        start_time = time.time()
        response = requests.post(
            f"{base_url}/converse",
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=180.0,
        )
        elapsed = time.time() - start_time
        
        response.raise_for_status()
        # L'API renvoie maintenant directement le chemin du fichier en texte brut
        wav_path = response.text.strip()
        
        print_success(f"Pipeline complète réussie en {elapsed:.1f}s")
        print_info(f"Fichier WAV: {wav_path}")
        
        if wav_path:
            wav_file = Path(wav_path)
            if wav_file.exists():
                file_size = wav_file.stat().st_size
                print_success(f"Fichier WAV vérifié: {file_size} bytes")
            else:
                print_error(f"Fichier WAV introuvable: {wav_path}")
        
        return True
    except requests.exceptions.HTTPError as e:
        error_detail = "Erreur inconnue"
        try:
            error_data = e.response.json()
            error_detail = error_data.get("detail", str(error_data))
        except (ValueError, KeyError):
            error_detail = e.response.text or str(e)
        
        print_error(f"Erreur HTTP {e.response.status_code}: {error_detail}")
        
        # Suggestions basées sur le type d'erreur
        if "LM Studio" in str(error_detail):
            print_warning("→ Vérifiez que LM Studio est démarré et accessible")
            print_warning("→ Vérifiez l'URL dans .env: AVATAR_LMSTUDIO__ENDPOINT")
            print_warning("→ Vérifiez que le modèle est chargé dans LM Studio")
        elif "XTTS" in str(error_detail) or "TTS" in str(error_detail):
            print_warning("→ Vérifiez que le modèle XTTS peut être chargé")
            print_warning("→ Vérifiez le chemin du fichier de référence vocale si configuré")
            print_warning("→ Vérifiez que CUDA est disponible si USE_CUDA=True")
        else:
            print_warning("→ Vérifiez les logs du serveur pour plus de détails")
        
        return False
    except requests.exceptions.Timeout:
        print_error("Timeout - Le serveur a pris trop de temps à répondre.")
        print_warning("Vérifiez que LM Studio et XTTS sont bien démarrés.")
        return False
    except KeyboardInterrupt:
        print_warning("Test interrompu par l'utilisateur.")
        return False
    except Exception as e:
        print_error(f"Erreur lors du test d'enregistrement: {e}")
        return False


def main():
    """Fonction principale du script de test."""
    print(f"\n{Colors.BOLD}{Colors.BLUE}")
    print("╔════════════════════════════════════════════════════════════╗")
    print("║     Test End-to-End - Realtime Avatar API                 ║")
    print("╚════════════════════════════════════════════════════════════╝")
    print(Colors.RESET)
    
    # Configuration
    base_url = "http://127.0.0.1:8001"
    if len(sys.argv) > 1:
        base_url = sys.argv[1]
    
    print_info(f"URL du serveur: {base_url}")
    print_info("Assurez-vous que le serveur est démarré avant de continuer.\n")
    
    input("Appuyez sur Entrée pour commencer les tests...")
    
    results = []
    
    # Test 1: Health check
    results.append(test_health(base_url))
    if not results[0]:
        print_error("\nLe serveur n'est pas accessible. Arrêt des tests.")
        sys.exit(1)
    
    # Test 2: Converse avec override (bypass micro)
    results.append(test_converse_with_override(base_url))
    
    # Test 3: Converse avec enregistrement réel (optionnel)
    results.append(test_converse_with_recording(base_url))
    
    # Résumé final
    print_header("Résumé des tests")
    
    test_names = [
        "Health check",
        "Pipeline avec texte simulé",
        "Pipeline avec enregistrement réel",
    ]
    
    for i, (name, passed) in enumerate(zip(test_names, results), 1):
        if passed:
            print_success(f"Test {i}: {name}")
        else:
            print_error(f"Test {i}: {name}")
    
    total_passed = sum(results)
    total_tests = len([r for r in results if r is not None])
    
    print(f"\n{Colors.BOLD}Résultat final: {total_passed}/{total_tests} test(s) réussi(s){Colors.RESET}\n")
    
    if all(results):
        print_success("Tous les tests sont passés ! L'application est prête pour l'intégration Unreal.")
        sys.exit(0)
    else:
        print_error("Certains tests ont échoué. Vérifiez les erreurs ci-dessus.")
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n{Colors.YELLOW}Tests interrompus par l'utilisateur.{Colors.RESET}")
        sys.exit(130)

