import re
import sys
import ollama
from rag import search

CUTOFF = 2
REFUSAL = "I can't find that in the documents."

SYSTEM_PROMPT = f"""You are a helpful assistant that answers questions strictly from the supplied text.
Follow these rules:
1. Use ONLY the supplied text to answer. Do not use outside knowledge or guess.
2. Put the source label (like [S1] or [S2]) right after each fact you state.
3. If the answer is not in the supplied text, reply with exactly: {REFUSAL}"""


# Gathers the context that will be used for the prompt
def build_context(results):
    blocks = []
    sources = {}

    for idx, (distance, meta, text) in enumerate(results, 1):
        label = f"S{idx}"
        sources[label] = {
            "file": meta.get("file", "unknown file"),
            "place": meta.get("place", "unknown place"),  # already says "page 3"
        }
        blocks.append(f"[{label}]\n{text}")  # the model sees no file or page

    return "\n\n".join(blocks), sources


# Counts only labels inside square brackets, such as [S1] or [S1, S3]
def extract_labels(reply):
    found = []
    for inside in re.findall(r"\[([^\]]*)\]", reply):
        found += re.findall(r"\bS\d+\b", inside)
    return list(dict.fromkeys(found))  # removes repeats, keeps order


# Formatting the citations with respect to the contexts
def format_citations(labels, sources):
    lines = []
    for label in labels:
        info = sources[label]  # Gate C already blocked unknown labels
        lines.append(f"- {label}: {info['file']}, {info['place']}")
    return "\n".join(lines)


# Finds the relevant chunks with rag.py, then asks the LLM
def answer(question):
    results = search(question)

    # GATE A: retrieval cutoff
    if not results or results[0][0] > CUTOFF:
        best = results[0][0] if results else None
        print(f"[gate] Gate A fired (best distance={best}, cutoff={CUTOFF})")
        return REFUSAL, {}, [], "Gate A"

    context_str, sources = build_context(results)
    user_message = f"Sources:\n{context_str}\n\nQuestion: {question}"

    reply = ollama.chat(
        model="qwen3.5:2b",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        options={"temperature": 0, "num_ctx": 8192},
        think=False,  # no hidden reasoning
    )
    content = reply["message"]["content"]

    # GATE B: refusal detector (ignores a missing period or a curly apostrophe)
    if REFUSAL.rstrip(".").lower() in content.lower().replace("’", "'"):
        print("[gate] Gate B fired (refusal detected in reply)")
        return REFUSAL, sources, [], "Gate B"

    # GATE C: citation must exist and be one we sent
    labels = extract_labels(content)
    unknown = [label for label in labels if label not in sources]
    if not labels or unknown:
        print(f"[gate] Gate C fired (labels={labels}, unknown={unknown})")
        return REFUSAL, sources, labels, "Gate C"

    print(f"[gate] PASS (labels={labels})")
    return content, sources, labels, "PASS"


# Asks one question and prints the result
def show(question):
    reply_text, sources, labels, gate = answer(question)
    print(f"\nQuestion: {question}")
    print(f"Gate: {gate}")
    print(f"Answer: {reply_text}")
    if gate == "PASS":
        print("Sources used:")
        print(format_citations(labels, sources))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        show(" ".join(sys.argv[1:]))
    else:
        show("What is the main topic of this document?")
        show("How much are plane tickets to Tokyo?")