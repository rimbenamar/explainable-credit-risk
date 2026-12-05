"""Optional Ollama integration: verbalize SHAP facts, never recompute risk."""
import json
import os
from urllib.request import Request, urlopen


def verbalize(result):
    facts = {"probability": result["probability_default"], "factors": [{"feature": f["feature"], "shap": f["shap"], "direction": f["direction"]} for f in result["top_factors"]]}
    model = os.getenv("OLLAMA_MODEL")
    if not model:
        return {"mode": "template", "text": "Probabilité estimée : {:.1%}. ".format(facts["probability"]) + "; ".join(f'{f["feature"]}: {f["direction"]} ({f["shap"]:+.3f} log-odds)' for f in facts["factors"]) + ". Ces contributions ne démontrent pas de causalité."}
    prompt = "En français, reformule uniquement ces faits SHAP, sans inventer de cause ni modifier les chiffres. Pas de recommandation de crédit. " + json.dumps(facts)
    request = Request("http://127.0.0.1:11434/api/generate", data=json.dumps({"model": model, "prompt": prompt, "stream": False}).encode(), headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=30) as response:
        body = json.load(response)
    return {"mode": "genai", "text": body["response"], "warning": "Texte généré, à vérifier avec les facteurs numériques."}
