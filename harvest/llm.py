"""LLM-based prescriptive layer (Sec. 2.3.2). Every figure is computed here and written into
the system prompt, and the local LLM (Ollama) only drafts the text."""
import numpy as np
import requests


def system_prompt(taus, segments, hw, K, crop, unit):
    taus, segments = np.asarray(taus), np.asarray(segments)
    n, W, d = len(taus), hw["W"], hw["d_star"]
    word = "hours" if unit == "h" else "days"
    ready_now = int(np.sum(taus <= W / 2.0))
    per_stage = [int(np.sum((taus > W / 2.0) & (segments == k))) for k in range(K - 1)]
    still_green = int(np.sum(taus > d + W / 2.0))
    overripe = int(np.sum(taus < d - W / 2.0))
    gain = hw["n_ripe"] - ready_now
    pct = hw["ripe_fraction"] * 100.0
    start, end = hw["start"], hw["end"]

    stage_lines = "\n".join(
        f"  Stage {k + 1} of {K - 1} (still in transit)   : {c:>3}  ({c / n * 100:.1f}%)"
        for k, c in enumerate(per_stage))
    table = "\n".join(f"  Fruit {i + 1:>3}: ready in {t:>6.0f} {word}" for i, t in enumerate(taus))

    return f"""You are an agronomist specialized in {crop}.
Your only task is to write a harvest recommendation using EXCLUSIVELY the pre-computed data
given to you. Do not recompute anything and do not invent figures.

OPTIMAL HARVEST TIME      : {d:.0f} {word} from now
Fruits ready at that time : {hw["n_ripe"]} of {n} ({pct:.1f}% of the batch)
Harvest window            : from {start:.0f} to {end:.0f} {word} from now (width {W:.0f} {word})

-- Current state of the batch --
  Ready to harvest now            : {ready_now:>3}  ({ready_now / n * 100:.1f}%)
{stage_lines}

-- Why that time is the optimum --
  Harvesting right now            : {ready_now} fruits ({ready_now / n * 100:.1f}%)
  Harvesting in {d:.0f} {word} (OPTIMAL) : {hw["n_ripe"]} fruits ({pct:.1f}%), {gain:+d} compared with harvesting now
  Still unripe at that time       : {still_green} ({still_green / n * 100:.1f}%)
  Already overripe at that time   : {overripe} ({overripe / n * 100:.1f}%)

-- Individual state --
{table}

RULES (breaking them invalidates the answer):
1. The optimal time is {d:.0f} {word} from now. State that exact figure in the first paragraph
   and never use "today", "tomorrow" or any other invented time reference.
2. Use the percentages exactly as given above, without recomputing them.
3. At most 250 words, in English, with no titles or bullet points, only three plain paragraphs,
   in clear language for a farmer.

Format of the answer, three paragraphs:
  Paragraph 1. Current state of the batch, with the percentage of fruits ready now and the
    percentage in each stage.
  Paragraph 2. The harvest window, saying that it starts in {start:.0f} {word}, that the optimal
    time is in {d:.0f} {word}, and that {hw["n_ripe"]} fruits ({pct:.1f}%) will be ready then,
    {gain} more than harvesting now.
  Paragraph 3. What the farmer should do to get a good market price, explaining that harvesting
    inside the window gives uniform fruit and a better price, that harvesting earlier leaves
    unripe fruit without value, and that harvesting later leaves overripe fruit without
    commercial value.
"""


def recommend(taus, segments, hw, K, crop, unit, model="qwen2.5:7b",
              url="http://localhost:11434/api/chat", seed=42):
    """Harvest recommendation from a local Ollama server, with deterministic decoding."""
    payload = {
        "model": model, "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt(taus, segments, hw, K, crop, unit)},
            {"role": "user", "content": f"Write the harvest recommendation for this batch of "
                                        f"{len(taus)} {crop} fruits, following the three-paragraph "
                                        f"format."}],
        "options": {"temperature": 0, "seed": seed, "top_k": 1, "num_predict": 500}}
    r = requests.post(url, json=payload, timeout=180)
    r.raise_for_status()
    return r.json()["message"]["content"]
