# Asistente de manuales técnicos · RAG 100 % local

Chat que responde preguntas sobre manuales técnicos en PDF **sin enviar nada a internet**:
el modelo de lenguaje, los embeddings y el índice viven en tu ordenador. Cada respuesta
cita el archivo y la página exacta de la que sale, y si el manual no contiene la respuesta
lo dice en lugar de inventarla.

![Chat respondiendo sobre un código de error de una caldera, con las páginas del manual citadas debajo de cada respuesta](docs/captura_chat.png)

> *English summary:* a fully local Retrieval-Augmented Generation assistant for Spanish
> technical manuals (PDF). LlamaIndex + Ollama (`qwen2.5:3b`) + multilingual E5 embeddings,
> hybrid semantic + BM25 retrieval, incremental per-file indexing, page-level citations,
> FastAPI backend and a dependency-free chat UI.

## Qué hace

- **Pregunta en lenguaje natural** — «me ha saltado el error 01, ¿qué puede ser?» — y responde
  con el significado y los pasos de solución, citando `manual.pdf · pág. 32`.
- **No inventa:** responde solo con el contenido del manual; si no está, contesta
  «No encuentro esa información en el manual técnico.».
- **Entiende preguntas de seguimiento** («¿y eso qué es?») usando la conversación previa.
- **Varios manuales a la vez**, en subcarpetas incluidas.

## Arquitectura

```mermaid
flowchart LR
    UI["index.html<br/>chat (HTML+JS puro)"] -- "POST /chat<br/>{pregunta, historial}" --> API["FastAPI<br/>backend.py"]
    API --> C["Reescritura de la pregunta<br/>con el historial (LLM)"]
    C --> X["Ampliación de términos<br/>error 1 → E01 / E 01<br/>bloqueada → desbloquear, RESET"]
    X --> S["Búsqueda semántica<br/>multilingual-e5-small"]
    X --> K["Búsqueda por palabras<br/>BM25 + stemmer español"]
    S --> F["Fusión<br/>Reciprocal Rank Fusion"]
    K --> F
    F --> L["Ollama · qwen2.5:3b<br/>prompt estricto en castellano"]
    L --> API
    API -- "{respuesta, fuentes[archivo, página]}" --> UI
```

## Decisiones de diseño

| Problema | Solución |
|---|---|
| Las páginas casi vacías (portadas, cabeceras repetidas) «se parecían» a cualquier pregunta corta y desplazaban a las buenas | Al indexar se detectan y eliminan las líneas que se repiten en más de la mitad de las páginas, y se descartan las páginas sin contenido útil |
| Los embeddings pequeños confunden códigos exactos (`E 01`, referencias de piezas) | **Búsqueda híbrida**: semántica + BM25, fusionadas con Reciprocal Rank Fusion |
| El usuario escribe «error 1» y el manual dice «E 01» | Normalización de códigos de error y lista de términos relacionados para síntomas habituales |
| Un modelo de 3B tiende a inventar números de página | Las fuentes **no las escribe el LLM**: salen de los metadatos reales de los fragmentos recuperados |
| Reindexar 15 manuales por añadir uno es lento | **Indexación incremental por archivo**: una huella SHA-256 por PDF detecta altas, bajas y cambios; solo se procesa lo que cambió, y una interrupción a mitad se retoma sin duplicar |
| Preguntas de seguimiento sin contexto | El chat envía los últimos mensajes y el backend reescribe la pregunta como independiente antes de buscar |

## Puesta en marcha

Requisitos: Python 3.10+ (probado con 3.11), [uv](https://docs.astral.sh/uv/) y [Ollama](https://ollama.com).

```bash
# 1. Modelo local
ollama pull qwen2.5:3b

# 2. Entorno e instalación
uv venv -p 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt

# 3. Copia tus manuales en PDF
mkdir -p manuales   # y mete ahí los PDF

# 4. Arranque: comprueba Ollama, levanta el backend y abre el chat
python iniciar_prueba.py
```

El primer arranque descarga el modelo de embeddings (~470 MB) e indexa los PDF; los
siguientes cargan el índice al instante y solo reprocesan los manuales que hayan cambiado.

## API

```http
POST http://localhost:8000/chat
Content-Type: application/json

{"pregunta": "¿Cómo desbloqueo la caldera?", "historial": []}
```

```json
{
  "respuesta": "Para desbloquear la instalación:\n1. Pulse la tecla RESET...\n\nFuentes: manual.pdf (pág. 32)",
  "fuentes": [{"archivo": "manual.pdf", "pagina": "32"}]
}
```

`GET /salud` indica si el índice está cargado.

## Estructura

```
backend.py          # ingesta incremental, búsqueda híbrida, prompts y API FastAPI
index.html          # interfaz de chat autocontenida (sin dependencias)
iniciar_prueba.py   # comprobaciones + arranque del backend + apertura del navegador
manuales/           # tus PDF (no se versiona)
storage/            # índice vectorial y huella de los manuales (no se versiona)
```

## Limitaciones

- Con un modelo de 3B las respuestas tardan entre 5 y 20 s en un portátil y el castellano
  puede tener algún fallo puntual; cambiar el modelo es una línea en `backend.py`.
- PDF escaneados (imagen sin texto) necesitarían OCR previo.
- Probado con un manual de caldera de gas en castellano, que no se incluye en el
  repositorio por tener copyright del fabricante.

## Licencia

MIT
