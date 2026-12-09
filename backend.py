# =============================================================================
#  backend.py — RAG 100 % local sobre manuales técnicos en PDF
#  LlamaIndex + Ollama (qwen2.5:3b) + embeddings multilingual-e5-small + FastAPI
#
#  Requiere Python 3.10 o superior (LlamaIndex actual no funciona con 3.9).
#
#  Instalación de dependencias:
#    pip install -r requirements.txt
#
#  Modelo local (con Ollama ya instalado):
#    ollama pull qwen2.5:3b
#
#  Arranque:
#    python backend.py          (o: uvicorn backend:app --port 8000)
# =============================================================================
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from llama_index.core import (
    PromptTemplate,
    QueryBundle,
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.retrievers.bm25 import BM25Retriever
import Stemmer

# -----------------------------------------------------------------------------
# Configuración
# -----------------------------------------------------------------------------
DIR_MANUALES = "./manuales"
DIR_STORAGE = "./storage"
ARCHIVO_HUELLA = os.path.join(DIR_STORAGE, "huella_manuales.json")
# Súbelo cuando cambie cómo se procesan los PDF: fuerza a regenerar ./storage.
# v3: limpieza de cabeceras/pies repetidos y páginas vacías.
VERSION_HUELLA = 3
SEP_ID = "::"  # separa archivo y página en los IDs: "manual.pdf::p3"
OLLAMA_URL = "http://localhost:11434"
TOP_K = 5  # nº de fragmentos que llegan al LLM
TOP_K_CANDIDATOS = 8  # candidatos de cada buscador (semántico y por palabras) antes de fusionar
MIN_CARACTERES_PAGINA = 80  # páginas con menos texto útil (portadas, contraportadas) se ignoran
MAX_TURNOS_HISTORIAL = 6  # mensajes previos que se usan para entender preguntas de seguimiento
NO_ENCONTRADO = "No encuentro esa información en el manual técnico."

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("rag")

# LLM local servido por Ollama.
# context_window amplía el num_ctx de Ollama (2048 por defecto) para que
# quepan los fragmentos recuperados + el prompt.
Settings.llm = Ollama(
    model="qwen2.5:3b",
    base_url=OLLAMA_URL,
    request_timeout=120.0,
    temperature=0.1,
    context_window=8192,
)

# Embeddings multilingües. Los modelos E5 esperan los prefijos
# "query: " (preguntas) y "passage: " (documentos) para rendir bien.
Settings.embed_model = HuggingFaceEmbedding(
    model_name="intfloat/multilingual-e5-small",
    query_instruction="query: ",
    text_instruction="passage: ",
)

# Troceado: chunks de 512 tokens con solapamiento de 50.
Settings.node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)
Settings.chunk_size = 512
Settings.chunk_overlap = 50

# -----------------------------------------------------------------------------
# Prompts estrictos en castellano
# -----------------------------------------------------------------------------
QA_PROMPT = PromptTemplate(
    "Eres un asistente técnico que responde SIEMPRE en castellano.\n"
    "Responde ÚNICAMENTE con la información del CONTEXTO, que son fragmentos "
    "extraídos de un manual técnico. No uses conocimientos propios ni inventes datos.\n"
    "Si el contexto no contiene la respuesta, responde exactamente y sin añadir nada más:\n"
    f"{NO_ENCONTRADO}\n"
    "Si el contexto sí la contiene, da una respuesta COMPLETA y útil para quien tiene "
    "el aparato delante: explica qué significa y enumera TODOS los pasos, causas o "
    "soluciones que indique el contexto, en el orden en que aparecen. "
    "No te limites a repetir un código o una palabra.\n"
    "Los códigos de error pueden escribirse de varias formas: 'error 01', 'E01' y 'E 01' "
    "son el mismo código. Si el usuario dice que el aparato está bloqueado o en avería, "
    "busca en el contexto cómo desbloquearlo o rearmarlo.\n"
    "Usa **negritas** para lo importante y listas numeradas para los pasos.\n"
    "No escribas tú la lista de fuentes: el sistema la añadirá automáticamente.\n"
    "\n"
    "---------------------\n"
    "CONTEXTO:\n"
    "{context_str}\n"
    "---------------------\n"
    "\n"
    "PREGUNTA: {query_str}\n"
    "RESPUESTA:"
)

REFINE_PROMPT = PromptTemplate(
    "Eres un asistente técnico que responde SIEMPRE en castellano.\n"
    "Pregunta original: {query_str}\n"
    "Respuesta actual: {existing_answer}\n"
    "Tienes nuevo contexto del manual técnico:\n"
    "---------------------\n"
    "{context_msg}\n"
    "---------------------\n"
    "Mejora la respuesta actual SOLO si el nuevo contexto aporta información relevante; "
    "si no, repite la respuesta actual sin cambios. No uses conocimientos propios. "
    f"Si ningún contexto contiene la respuesta, responde exactamente: {NO_ENCONTRADO}\n"
    "RESPUESTA:"
)

# Convierte una pregunta de seguimiento ("¿y eso qué es?") en una pregunta
# completa usando la conversación previa, para poder buscar en el manual.
CONDENSAR_PROMPT = (
    "A continuación tienes una conversación entre un usuario y un asistente técnico "
    "sobre un manual, y un nuevo mensaje del usuario.\n"
    "Reescribe el nuevo mensaje como UNA pregunta completa e independiente en castellano, "
    "incluyendo los datos de la conversación que necesite (aparato, código de error, "
    "pieza, etc.). Conserva las palabras y el sujeto del usuario: si dice que algo "
    "'se ha quedado bloqueado' habla del aparato, no de una pieza. Solo añade lo que falte. "
    "Si el nuevo mensaje ya se entiende solo, devuélvelo igual.\n"
    "Escribe SOLO la pregunta reescrita, sin explicaciones.\n\n"
    "CONVERSACIÓN:\n{historial}\n\n"
    "NUEVO MENSAJE: {pregunta}\n"
    "PREGUNTA REESCRITA:"
)


# -----------------------------------------------------------------------------
# Ingesta / persistencia
# -----------------------------------------------------------------------------
def listar_pdfs() -> List[str]:
    """Rutas de todos los PDF de ./manuales (recursivo), ordenadas."""
    rutas = []
    for raiz, _dirs, archivos in os.walk(DIR_MANUALES):
        for nombre in archivos:
            if nombre.lower().endswith(".pdf"):
                rutas.append(os.path.join(raiz, nombre))
    return sorted(rutas)


def huella_manuales() -> Dict[str, dict]:
    """Huella actual de ./manuales: {ruta_relativa: {bytes, sha256}} por cada PDF.

    El SHA-256 detecta también un PDF sustituido por otro con el mismo nombre.
    """
    huella = {}
    for ruta in listar_pdfs():
        sha = hashlib.sha256()
        with open(ruta, "rb") as f:
            for bloque in iter(lambda: f.read(1 << 20), b""):
                sha.update(bloque)
        rel = os.path.relpath(ruta, DIR_MANUALES)
        huella[rel] = {"bytes": os.path.getsize(ruta), "sha256": sha.hexdigest()}
    return huella


def leer_huella_guardada() -> Optional[dict]:
    """Contenido de storage/huella_manuales.json, o None si falta o es de otro formato."""
    try:
        with open(ARCHIVO_HUELLA, encoding="utf-8") as f:
            datos = json.load(f)
    except (OSError, ValueError):
        return None
    if datos.get("version") != VERSION_HUELLA or not isinstance(datos.get("manuales"), dict):
        return None
    return datos


def guardar_huella(datos: dict) -> None:
    """Escribe la huella de forma atómica (archivo temporal + rename)."""
    datos["version"] = VERSION_HUELLA
    datos["actualizado"] = ahora()
    tmp = ARCHIVO_HUELLA + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=2)
    os.replace(tmp, ARCHIVO_HUELLA)


def ahora() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _archivo_de_doc(doc_id: str) -> str:
    """'carpeta/manual.pdf::p3' -> 'carpeta/manual.pdf'."""
    return doc_id.rsplit(SEP_ID, 1)[0]


def quitar_archivo(indice: VectorStoreIndex, rel: str) -> int:
    """Elimina del índice todas las páginas de un PDF. Devuelve cuántas quitó."""
    ids = [d for d in indice.ref_doc_info if _archivo_de_doc(d) == rel]
    for doc_id in ids:
        indice.delete_ref_doc(doc_id, delete_from_docstore=True)
    return len(ids)


def _patron_linea(linea: str) -> str:
    """Línea normalizada para detectar cabeceras/pies: sin espacios extra y con
    los números sustituidos ('ES • 32664Y4500 • E' -> 'es • #y# • e')."""
    return re.sub(r"\d+", "#", " ".join(linea.split())).lower()


def limpiar_paginas(paginas: list) -> list:
    """Quita cabeceras y pies que se repiten en muchas páginas (nº de página,
    referencia del documento, selector de idiomas...) y descarta las páginas
    que se quedan casi vacías (portadas, contraportadas, páginas de dibujos).

    Sin esto, esas páginas sin contenido 'se parecen' a cualquier pregunta
    corta y desplazan a los fragmentos buenos.
    """
    lineas_por_pagina = [[l for l in p.text.splitlines() if l.strip()] for p in paginas]
    frecuencia = Counter()
    for lineas in lineas_por_pagina:
        frecuencia.update({_patron_linea(l) for l in lineas if len(l.strip()) <= 60})
    umbral = max(3, len(paginas) // 2)
    repetidas = {patron for patron, n in frecuencia.items() if n >= umbral}

    limpias = []
    for pagina, lineas in zip(paginas, lineas_por_pagina):
        texto = "\n".join(l for l in lineas if _patron_linea(l) not in repetidas).strip()
        if len(texto) >= MIN_CARACTERES_PAGINA:
            pagina.set_content(texto)
            limpias.append(pagina)
    return limpias


def indexar_archivo(indice: VectorStoreIndex, rel: str) -> int:
    """Lee un PDF, lo limpia, lo trocea y añade sus fragmentos al índice.
    Devuelve el nº de páginas con contenido indexadas."""
    ruta = os.path.join(DIR_MANUALES, rel)
    # PDFReader genera un Document por página con metadatos
    # 'file_name' y 'page_label' (número de página del PDF).
    paginas = SimpleDirectoryReader(input_files=[ruta]).load_data()
    for i, doc in enumerate(paginas):
        # ID estable por archivo y página: permite borrar luego solo este PDF.
        doc.id_ = f"{rel}{SEP_ID}p{i}"
    total = len(paginas)
    paginas = limpiar_paginas(paginas)
    if total != len(paginas):
        log.info("   %d de %d páginas sin contenido útil se ignoran", total - len(paginas), total)
    nodos = Settings.node_parser.get_nodes_from_documents(paginas)
    indice.insert_nodes(nodos)
    return len(paginas)


def cargar_o_crear_indice() -> VectorStoreIndex:
    """Sincroniza ./storage con los PDF de ./manuales, archivo por archivo.

    - PDF nuevo        -> se indexa solo ese.
    - PDF borrado      -> se quitan solo sus fragmentos.
    - PDF modificado   -> se quita el viejo y se indexa el nuevo.
    - Sin cambios      -> se carga el índice tal cual.
    Tras cada PDF se guarda el índice y la huella, así que si el proceso
    se interrumpe, el siguiente arranque continúa donde se quedó.
    """
    if not os.path.isdir(DIR_MANUALES):
        os.makedirs(DIR_MANUALES)
        raise RuntimeError(f"He creado {DIR_MANUALES}/. Copia ahí tus PDF y vuelve a arrancar.")

    actual = huella_manuales()
    if not actual:
        raise RuntimeError(f"No hay ningún PDF en {DIR_MANUALES}/. Copia ahí tu manual.")

    guardada = leer_huella_guardada() if os.path.isdir(DIR_STORAGE) else None
    if os.path.isdir(DIR_STORAGE) and guardada is None:
        # storage/ de una versión anterior o dañado: se regenera desde cero.
        log.info("%s no tiene una huella válida: se regenera desde cero.", DIR_STORAGE)
        shutil.rmtree(DIR_STORAGE)

    if guardada is None:
        guardada = {"creado": ahora(), "manuales": {}}
        indice = VectorStoreIndex(nodes=[])
    else:
        log.info("Cargando índice desde %s ...", DIR_STORAGE)
        storage_context = StorageContext.from_defaults(persist_dir=DIR_STORAGE)
        indice = load_index_from_storage(storage_context)  # type: ignore[assignment]

    registrados = guardada["manuales"]
    en_indice = {_archivo_de_doc(d) for d in indice.ref_doc_info}

    borrados = sorted((set(registrados) | en_indice) - set(actual))
    pendientes = sorted(
        rel for rel, h in actual.items()
        if {k: registrados.get(rel, {}).get(k) for k in h} != h
    )

    if not borrados and not pendientes:
        log.info("Manuales sin cambios (%d PDF). Índice listo.", len(actual))
        return indice

    def guardar() -> None:
        os.makedirs(DIR_STORAGE, exist_ok=True)
        indice.storage_context.persist(persist_dir=DIR_STORAGE)
        guardar_huella(guardada)

    for rel in borrados:
        n = quitar_archivo(indice, rel)
        registrados.pop(rel, None)
        log.info("🗑  Quitado %s (%d páginas)", rel, n)
    if borrados:
        guardar()

    for i, rel in enumerate(pendientes, 1):
        reemplazado = quitar_archivo(indice, rel) > 0
        log.info("%s %s (%d/%d)...", "Reindexando" if reemplazado else "Indexando", rel, i, len(pendientes))
        n = indexar_archivo(indice, rel)
        registrados[rel] = {**actual[rel], "indexado": ahora()}
        guardar()
        log.info("✅ %s: %d páginas", rel, n)

    log.info("Índice actualizado: %d PDF en total.", len(actual))
    return indice


def _orden_pagina(pagina: str) -> tuple:
    """Ordena por el número final de la etiqueta ('7', 'ES:10'...) y deja
    las etiquetas sin número (i, ii...) al final."""
    m = re.search(r"(\d+)\s*$", pagina)
    return (0, int(m.group(1)), pagina) if m else (1, 0, pagina)


def extraer_fuentes(source_nodes) -> List[dict]:
    """Lista única y ordenada de {archivo, pagina} a partir de los nodos recuperados."""
    vistas = set()
    fuentes = []
    for sn in source_nodes:
        meta = sn.node.metadata or {}
        archivo = meta.get("file_name") or os.path.basename(meta.get("file_path", "desconocido"))
        pagina = str(meta.get("page_label", "?"))
        if (archivo, pagina) not in vistas:
            vistas.add((archivo, pagina))
            fuentes.append({"archivo": archivo, "pagina": pagina})
    fuentes.sort(key=lambda f: (f["archivo"], _orden_pagina(f["pagina"])))
    return fuentes


def formatear_citas(fuentes: List[dict]) -> str:
    """Texto final tipo: 'Fuentes: manual.pdf (págs. 3, 7)'."""
    por_archivo: dict = {}
    for f in fuentes:
        por_archivo.setdefault(f["archivo"], []).append(f["pagina"])
    partes = []
    for archivo, paginas in por_archivo.items():
        etiqueta = "pág." if len(paginas) == 1 else "págs."
        partes.append(f"{archivo} ({etiqueta} {', '.join(paginas)})")
    return "Fuentes: " + "; ".join(partes)


# -----------------------------------------------------------------------------
# API
# -----------------------------------------------------------------------------
motor = None  # query engine, se inicializa al arrancar


def crear_motor(indice: VectorStoreIndex) -> RetrieverQueryEngine:
    """Búsqueda híbrida: semántica (embeddings) + por palabras clave (BM25).

    La semántica entiende sinónimos y paráfrasis; BM25 acierta con términos
    exactos que los embeddings pequeños confunden (códigos 'E 01', referencias,
    nombres de piezas). Los dos rankings se fusionan con Reciprocal Rank Fusion.
    """
    semantico = indice.as_retriever(similarity_top_k=TOP_K_CANDIDATOS)
    palabras = BM25Retriever.from_defaults(
        docstore=indice.docstore,
        similarity_top_k=TOP_K_CANDIDATOS,
        stemmer=Stemmer.Stemmer("spanish"),
        language="es",
    )
    hibrido = QueryFusionRetriever(
        [semantico, palabras],
        mode="reciprocal_rerank",
        similarity_top_k=TOP_K,
        num_queries=1,  # sin generar variantes de la pregunta con el LLM
        use_async=False,
    )
    return RetrieverQueryEngine.from_args(
        hibrido,
        response_mode="compact",
        text_qa_template=QA_PROMPT,
        refine_template=REFINE_PROMPT,
    )


# Síntomas habituales en manuales técnicos -> términos con los que suelen
# aparecer en el texto. La búsqueda por palabras (BM25) solo encuentra
# coincidencias literales, y 'bloqueada' no comparte raíz con 'desbloquear'.
TERMINOS_RELACIONADOS = [
    (r"bloque", "bloqueo bloquea desbloquear desbloqueo RESET rearme"),
    (r"no (arranca|enciende|funciona)|no se enciende", "arranque encendido llama avería RESET"),
    (r"pierde (agua|presi)|baja la presi|presi[oó]n baja", "presión llenado llenar purgar fuga"),
    (r"\b(fuga|gotea|pierde)\b", "fuga estanqueidad junta"),
    (r"\b(ruido|vibra)", "ruido vibración purgar aire bomba"),
]


def ampliar_busqueda(pregunta: str) -> str:
    """Añade a la pregunta términos que mejoran la búsqueda por palabras:
    - variantes de los códigos de error: 'error 1' -> 'E01 E 01'
    - términos relacionados con síntomas: 'bloqueada' -> 'desbloquear RESET...'
    """
    extras = []
    for m in re.finditer(r"\b(?:error|err|c[oó]digo|aver[ií]a|e)\s*[-:]?\s*(\d{1,3})\b", pregunta, re.I):
        n = m.group(1).zfill(2)
        extras += [f"E{n}", f"E {n}"]
    for patron, terminos in TERMINOS_RELACIONADOS:
        if re.search(patron, pregunta, re.I):
            extras += terminos.split()
    return f"{pregunta} ({' '.join(dict.fromkeys(extras))})" if extras else pregunta


def condensar_pregunta(pregunta: str, historial: List["Turno"]) -> str:
    """Usa la conversación previa para convertir una pregunta de seguimiento
    en una pregunta completa. Sin historial, devuelve la pregunta tal cual."""
    if not historial:
        return pregunta
    lineas = []
    for t in historial[-MAX_TURNOS_HISTORIAL:]:
        quien = "Usuario" if t.rol == "usuario" else "Asistente"
        lineas.append(f"{quien}: {t.texto.strip()[:600]}")
    prompt = CONDENSAR_PROMPT.format(historial="\n".join(lineas), pregunta=pregunta)
    reescrita = str(Settings.llm.complete(prompt)).strip().strip('"').splitlines()
    reescrita = reescrita[0].strip() if reescrita else ""
    if reescrita:
        log.info("Pregunta reescrita: %r -> %r", pregunta, reescrita)
        return reescrita
    return pregunta


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global motor
    indice = cargar_o_crear_indice()
    motor = crear_motor(indice)
    log.info("Backend listo en http://localhost:8000")
    yield


app = FastAPI(title="RAG manual técnico (local)", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Turno(BaseModel):
    rol: str  # "usuario" | "asistente"
    texto: str


class Pregunta(BaseModel):
    pregunta: str
    historial: List[Turno] = []  # mensajes anteriores (opcional)


class Fuente(BaseModel):
    archivo: str
    pagina: str


class Respuesta(BaseModel):
    respuesta: str
    fuentes: List[Fuente]


@app.get("/salud")
def salud() -> dict:
    """Comprobación rápida de que el backend está listo."""
    return {"ok": motor is not None}


@app.post("/chat", response_model=Respuesta)
def chat(datos: Pregunta) -> Respuesta:
    # Endpoint síncrono: FastAPI lo ejecuta en un hilo y no bloquea el servidor.
    texto = datos.pregunta.strip()
    if not texto:
        raise HTTPException(status_code=400, detail="La pregunta está vacía.")
    if motor is None:
        raise HTTPException(status_code=503, detail="El índice aún se está cargando.")

    try:
        completa = condensar_pregunta(texto, datos.historial)
        if completa == texto:
            busqueda, para_llm = texto, texto
        else:
            # La reescritura de un modelo pequeño puede desviarse (p. ej. cambiar
            # "la caldera" por "el electrodo"), así que se busca con las dos
            # versiones y el LLM ve el mensaje original junto a la interpretación.
            busqueda = f"{texto} {completa}"
            para_llm = f"{texto}\n(Interpretación según la conversación previa: {completa})"
        candidatos = motor.retrieve(QueryBundle(ampliar_busqueda(busqueda)))
        resultado = motor.synthesize(QueryBundle(para_llm), candidatos)
    except Exception as exc:  # p. ej. Ollama apagado o timeout
        log.exception("Error consultando el modelo")
        raise HTTPException(status_code=502, detail=f"Error consultando Ollama: {exc}") from exc

    respuesta = str(resultado).strip()
    fuentes: Optional[List[dict]] = extraer_fuentes(resultado.source_nodes)

    # Si el modelo no encontró la respuesta (o no hay nada recuperado),
    # devolvemos la frase exacta y sin fuentes. Solo cuenta como "no encontrado"
    # si la respuesta ES esa frase, no si la menciona junto a otra información útil.
    no_encontrado = NO_ENCONTRADO.rstrip(".").lower()
    if not respuesta or not fuentes or (
        no_encontrado in respuesta.lower() and len(respuesta) < len(NO_ENCONTRADO) + 40
    ):
        return Respuesta(respuesta=NO_ENCONTRADO, fuentes=[])

    # Las páginas se añaden desde los metadatos reales, no las escribe el LLM,
    # así nunca se inventa un número de página.
    respuesta = f"{respuesta}\n\n{formatear_citas(fuentes)}"
    return Respuesta(respuesta=respuesta, fuentes=[Fuente(**f) for f in fuentes])


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
