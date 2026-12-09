"""
iniciar_prueba.py — arranca la prueba del RAG local de un solo golpe.

1. Comprueba ./manuales (la crea si falta y pide que metas tu PDF).
2. Comprueba que Ollama responde en localhost:11434 (y que tiene qwen2.5:3b).
3. Lanza backend.py (FastAPI) en segundo plano, espera a que esté listo
   y abre index.html en el navegador predeterminado.

Uso:  python iniciar_prueba.py      (Ctrl+C para parar el backend)
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
DIR_MANUALES = RAIZ / "manuales"
OLLAMA_URL = "http://localhost:11434"
BACKEND_URL = "http://localhost:8000"
MODELO = "qwen2.5:3b"
ESPERA_MAX_S = 900  # la primera indexación (y descarga de embeddings) puede tardar


def get_json(url: str, timeout: float = 3.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def comprobar_manuales() -> bool:
    if not DIR_MANUALES.is_dir():
        DIR_MANUALES.mkdir(parents=True)
        print(f"📁 He creado la carpeta {DIR_MANUALES}")
        print("   Copia ahí tu manual en PDF y vuelve a ejecutar este script.")
        return False

    pdfs = sorted(p.name for p in DIR_MANUALES.rglob("*") if p.suffix.lower() == ".pdf")
    if not pdfs:
        print(f"📁 La carpeta {DIR_MANUALES} está vacía.")
        print("   Copia ahí tu manual en PDF y vuelve a ejecutar este script.")
        return False

    print(f"✅ Manuales encontrados ({len(pdfs)}): {', '.join(pdfs)}")
    print("   El backend indexará solo los PDF nuevos o cambiados y quitará los borrados.")
    return True


def comprobar_ollama() -> bool:
    try:
        datos = get_json(f"{OLLAMA_URL}/api/tags")
    except (urllib.error.URLError, OSError, ValueError):
        print(f"❌ Ollama no responde en {OLLAMA_URL}.")
        print("   Ábrelo (app de Ollama) o ejecuta en otra terminal:  ollama serve")
        return False

    modelos = [m.get("name", "") for m in datos.get("models", [])]
    print(f"✅ Ollama está corriendo en {OLLAMA_URL}")
    if not any(m == MODELO or m.startswith(MODELO + "-") for m in modelos):
        print(f"❌ Falta el modelo {MODELO}. Descárgalo con:  ollama pull {MODELO}")
        return False
    print(f"✅ Modelo {MODELO} disponible")
    return True


def esperar_backend(proceso: subprocess.Popen) -> bool:
    print("⏳ Arrancando el backend (la primera vez indexa los PDF y puede tardar)...")
    inicio = time.time()
    while time.time() - inicio < ESPERA_MAX_S:
        if proceso.poll() is not None:
            print("❌ El backend se ha cerrado. Revisa el error de arriba.")
            return False
        try:
            if get_json(f"{BACKEND_URL}/salud", timeout=2).get("ok"):
                print(f"✅ Backend listo en {BACKEND_URL}  ({time.time() - inicio:.0f} s)")
                return True
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(1.5)
    print("❌ El backend no ha respondido a tiempo.")
    return False


def main() -> int:
    print("=== Prueba RAG local ===\n")
    if not comprobar_manuales():
        return 1
    if not comprobar_ollama():
        return 1

    # Backend en segundo plano, con el mismo intérprete de Python.
    proceso = subprocess.Popen([sys.executable, str(RAIZ / "backend.py")], cwd=str(RAIZ))
    try:
        if not esperar_backend(proceso):
            proceso.terminate()
            return 1

        pagina = (RAIZ / "index.html").as_uri()
        print(f"🌐 Abriendo {pagina}")
        webbrowser.open(pagina)
        print("\nTodo listo. Pulsa Ctrl+C para detener el backend.\n")
        proceso.wait()
        return proceso.returncode or 0
    except KeyboardInterrupt:
        print("\n🛑 Deteniendo el backend...")
        proceso.terminate()
        try:
            proceso.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proceso.kill()
        return 0


if __name__ == "__main__":
    sys.exit(main())
