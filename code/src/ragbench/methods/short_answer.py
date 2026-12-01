"""Shared short-answer readout used by the ARM and ETC benchmark adapters."""

SHORT_ANSWER_SYSTEM = (
    "Answer the question using the provided documents. Output only the short "
    "final answer without explanations. For yes/no questions output only yes or no."
)


def short_answer_messages(question, documents):
    return [
        {"role": "system", "content": SHORT_ANSWER_SYSTEM},
        {
            "role": "user",
            "content": "Documents:\n"
            + "\n\n".join(d.doc_id + "\n" + d.text for d in documents)
            + "\n\nQuestion: " + question,
        },
    ]
