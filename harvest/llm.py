"""LLM-based prescriptive layer (Sec. 2.3.2). Every figure is computed here and written into
the system prompt, and the local LLM (Ollama) only drafts the text. The prompt is the Spanish
one used in the paper."""
import numpy as np
import requests


def system_prompt(taus, segments, hw, K, crop, unit):
    taus, segments = np.asarray(taus), np.asarray(segments)
    n, W, d = len(taus), hw["W"], hw["d_star"]
    word = "horas" if unit == "h" else "días"
    art = "las" if unit == "h" else "los"
    ready_now = int(np.sum(taus <= W / 2.0))
    per_stage = [int(np.sum((taus > W / 2.0) & (segments == k))) for k in range(K - 1)]
    still_green = int(np.sum(taus > d + W / 2.0))
    overripe = int(np.sum(taus < d - W / 2.0))
    gain = hw["n_ripe"] - ready_now
    pct = hw["ripe_fraction"] * 100.0
    start, end = hw["start"], hw["end"]

    stage_lines = "\n".join(
        f"  Etapa {k + 1} de {K - 1} (aun en transito)  : {c:>3}  ({c / n * 100:.1f}%)"
        for k, c in enumerate(per_stage))
    table = "\n".join(f"  Fruto {i + 1:>3}: lista en {t:>6.0f} {word}" for i, t in enumerate(taus))

    return f"""Eres un agronomo especialista en {crop}.
Tu unica tarea es redactar una recomendacion de cosecha usando EXCLUSIVAMENTE los datos
pre-calculados que se te entregan. No recalcules nada, no inventes cifras.

MOMENTO OPTIMO DE COSECHA : {d:.0f} {word} desde ahora
Frutos listos ese momento : {hw["n_ripe"]} de {n} ({pct:.1f}% del lote)
Ventana de cosecha        : de {start:.0f} a {end:.0f} {word} desde ahora (ancho {W:.0f} {word})

-- Estado actual del lote --
  Listos para cosechar ahora      : {ready_now:>3}  ({ready_now / n * 100:.1f}%)
{stage_lines}

-- Por que ese momento es el optimo --
  Cosechar ahora mismo            : {ready_now} frutos ({ready_now / n * 100:.1f}%)
  Cosechar a {art} {d:.0f} {word} (OPTIMO) : {hw["n_ripe"]} frutos ({pct:.1f}%), {gain:+d} respecto a cosechar ahora
  En ese momento seguiran verdes  : {still_green} ({still_green / n * 100:.1f}%)
  En ese momento ya estaran pasados: {overripe} ({overripe / n * 100:.1f}%)

-- Estado individual --
{table}

REGLAS (incumplirlas invalida la respuesta):
1. El momento optimo es a {art} {d:.0f} {word} desde ahora. Menciona esa cifra exacta en el
   primer parrafo y nunca uses "hoy", "manana" ni otra referencia temporal inventada.
2. Usa los porcentajes tal como estan arriba, sin recalcular.
3. Maximo 250 palabras, en espanol, sin titulos ni vinetas, solo tres parrafos corridos,
   con lexico claro para un agricultor.

Formato de la respuesta, tres parrafos:
  Parrafo 1. Estado actual del lote, con el porcentaje de frutos listos ahora y el de cada etapa.
  Parrafo 2. La ventana de cosecha, diciendo que empieza a {art} {start:.0f} {word}, que el momento
    optimo es a {art} {d:.0f} {word} y que ahi estaran listos {hw["n_ripe"]} frutos
    ({pct:.1f}%), {gain} mas que cosechando ahora.
  Parrafo 3. Que debe hacer el agricultor para obtener un buen pago de mercado, explicando que
    cosechar dentro de la ventana da fruta uniforme y de mejor precio, y que cosechar antes deja
    fruta verde sin valor mientras cosechar despues la deja pasada y sin valor comercial.
"""


def recommend(taus, segments, hw, K, crop, unit, model="qwen2.5:7b",
              url="http://localhost:11434/api/chat", seed=42):
    """Harvest recommendation from a local Ollama server, with deterministic decoding."""
    payload = {
        "model": model, "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt(taus, segments, hw, K, crop, unit)},
            {"role": "user", "content": f"Redacta la recomendacion de cosecha para este lote de "
                                        f"{len(taus)} frutos de {crop}, siguiendo el formato de "
                                        f"tres parrafos."}],
        "options": {"temperature": 0, "seed": seed, "top_k": 1, "num_predict": 500}}
    r = requests.post(url, json=payload, timeout=180)
    r.raise_for_status()
    return r.json()["message"]["content"]
