import json
import re
from time import perf_counter

from groq import APIConnectionError, APIStatusError, APITimeoutError, Groq

CITATION = re.compile(r"\[(S\d+)\]")
CITATION_LIKE = re.compile(r"\[(S\d+[^]]*)\]")

class GenerationError(RuntimeError):
    pass

def validate_citations(raw, passages):
    try:
        result = json.loads(raw)
        answer = result["answer"]
        status = result["status"]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError
    except (TypeError, ValueError, KeyError) as exc:
        raise GenerationError("Réponse du modèle illisible. Réessayez.") from exc
    citations = set(CITATION.findall(answer))
    labels = {p["citation"] for p in passages}
    if set(CITATION_LIKE.findall(answer)) != citations:
        raise GenerationError("La réponse générée contient un format de citation invalide.")
    if status == "insufficient" and not citations:
        return answer, [], True
    if status != "answer" or not citations or not citations <= labels:
        raise GenerationError("La réponse générée contient des références non vérifiables.")
    return answer, [p for p in passages if p["citation"] in citations], False

def generate_answer(messages, passages, settings):
    if not settings.api_key or settings.api_key == "gsk_votre_cle":
        raise GenerationError("Configurez GROQ_API_KEY dans .env.")
    start = perf_counter()
    try:
        client = Groq(api_key=settings.api_key, timeout=25, max_retries=1)
        effort = {"reasoning_effort": "low", "include_reasoning": False} if settings.model.startswith("openai/gpt-oss-") else {}
        result = client.chat.completions.create(
            model=settings.model, messages=messages, temperature=0.1,
            max_completion_tokens=650, response_format={"type": "json_object"}, **effort,
        )
    except APITimeoutError as exc:
        raise GenerationError("Le délai de réponse Groq a expiré.") from exc
    except APIConnectionError as exc:
        raise GenerationError("Connexion à Groq indisponible.") from exc
    except APIStatusError as exc:
        info = {401: "Authentification Groq refusée.", 403: "Accès Groq refusé.",
                404: "Modèle Groq indisponible.", 429: "Limite de débit Groq atteinte. Réessayez plus tard."}
        raise GenerationError(info.get(exc.status_code, f"Erreur Groq HTTP {exc.status_code}.")) from exc
    raw = result.choices[0].message.content
    answer, sources, insufficient = validate_citations(raw, passages)
    return {"answer": answer, "raw_response": raw, "sources": sources, "insufficient": insufficient,
            "generation_s": perf_counter() - start, "model": result.model,
            "usage": {k: getattr(result.usage, k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
            if result.usage else {}}
