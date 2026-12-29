import re
import sys
import ollama
from rag import MODEL as EMBED_MODEL, search

CUTOFF = 2
CHAT_MODEL = "qwen3.5.2b"
REFUSAL = "I can't find that in the documents."

# USD per 1,000,000 tokens (0.0 for local Ollama; set rates if proxying/pricing)
PRICES_PER_M = {
    EMBED_MODEL: {"input": 0.0, "output": 0.0},
    CHAT_MODEL: {"input": 0.0, "output": 0.0},
}

SYSTEM_PROMPT = f"""You are a helpful assistant that answers questions strictly from the supplied text.
Follow these rules:
1. Use ONLY the supplied text to answer. Do not use outside knowledge or guess.
2. Put the source label (like [S1] or [S2]) right after each fact you state.
3. If the answer is not in the supplied text, reply with exactly: {REFUSAL}"""

def cost_usd(model, input_tokens, output_tokens):
    rates = PRICES_PER_M.get(model, {"input": 0.0, "output": 0.0})
    return (
        (input_tokens / 1000) * rates["input"]
        + (output_tokens / 1000) * rates["output"]
    )

# Gathers the context that will be used for the prompt
def build_context(results):
    blocks = []
    sources = {}

    for idx, (distance, meta, text, chunk_id) in enumerate(results, 1):
        label = f"S{idx}"
        sources[label] = {
            "id": chunk_id,
            "file": meta.get("file", "unknown file"),
            "place": meta.get("place", "unknown place"),
            "text": text,
            "distance": distance,
        }
        blocks.append(f"[{label}]\n{text}")

    return "\n\n".join(blocks), sources


# Counts only labels inside square brackets, such as [S1] or [S1, S3]
def extract_labels(reply):
    found = []
    for inside in re.findall(r"\[([^\]]*)\]", reply):
        found += re.findall(r"\bS\d+\b", inside)
    return list(dict.fromkeys(found))  # removes repeats, keeps order


# Formatting the citations with respect to the contexts
def format_citations(chunks):
    return "\n".join(f"- {c['id']}: {c['file']}, {c['place']}" for c in chunks)


# Finds the relevant chunks with rag.py, then asks the LLM
def answer(question):
    results, embed_in = search(question)
    embed_cost = cost_usd(EMBED_MODEL, embed_in, 0)

    tokens = {
        "embed_input": embed_in,
        "chat_input": 0,
        "chat_output": 0,
        "total": embed_in,
    }
    cost = {
        "embed": embed_cost,
        "chat": 0.0,
        "total": embed_cost,
    }

    # GATE A: retrieval cutoff
    if not results or results[0][0] > CUTOFF:
        best = results[0][0] if results else None
        print(f"[gate] Gate A fired (best distance={best}, cutoff={CUTOFF})")
        return {
            "answer": REFUSAL,
            "refused": True,
            "gate": "Gate A",
            "chunks": [],
            "tokens": tokens,
            "cost_usd": cost,
        }

    
    context_str, sources = build_context(results)
    user_message = f"Sources:\n{context_str}\n\nQuestion: {question}"

    reply = ollama.chat(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        options={"temperature": 0, "num_ctx": 8192},
        think=False,  # no hidden reasoning
    )

    chat_in = reply.get("prompt_eval_count") or 0
    chat_out = reply.get("completion_eval_count") or 0
    chat_cost = cost_usd(CHAT_MODEL, chat_in, chat_out)

    tokens["chat_input"] = chat_in
    tokens["chat_output"] = chat_out
    tokens["total"] = embed_in + chat_in + chat_out
    cost["chat"] = chat_cost
    cost["total"] = embed_cost + chat_cost

    content = reply["message"]["content"]

    def refusal_payload(gate, labels=None):
        print(f"[gate] {gate} fired (labels={labels})")
        return {
            "answer": REFUSAL,
            "refused": True,
            "gate": gate,
            "chunks": [],
            "tokens": tokens,
            "cost_usd": cost,
        }

    # GATE B: refusal detector (ignores a missing period or a curly apostrophe)
    if REFUSAL.rstrip(".").lower() in content.lower().replace("’", "'"):
        return refusal_payload("Gate B")

    # GATE C: citation must exist and be one we sent
    labels = extract_labels(content)
    unknown = [label for label in labels if label not in sources]
    if not labels or unknown:
        return refusal_payload("Gate C", labels=labels)

    cited_chunks = [sources[label] for label in labels]
    print(f"[gate] PASS (labels={labels})")
    return {
        "answer": content,
        "refused": False,
        "gate": "PASS",
        "chunks": cited_chunks,
        "tokens": tokens,
        "cost_usd": cost,
    }


# Asks one question and prints the result
def show(question):
    result = answer(question)
    print(f"\nQuestion: {question}")
    print(f"Gate: {result['gate']} | Refused: {result['refused']}")
    print(f"Answer: {result['answer']}")
    print(f"Tokens: {result['tokens']} | Cost USD: {result['cost_usd']['total']:.6f}")
    if not result["refused"]:
        print("Sources used:")
        print(format_citations(result["chunks"]))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        show(" ".join(sys.argv[1:]))
    else:
        show("What is the main topic of this document?")
        show("How much are plane tickets to Tokyo?")