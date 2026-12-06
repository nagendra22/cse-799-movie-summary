"""Asking a language model directly for emotion ratings, with no training ("zero-shot").

The question is fixed here so that every film gets exactly the same one. The model is
asked how strongly viewers would feel each of the 20 emotions during one window, from 0
to 10, given the dialogue of the window and the dialogue before it.
"""
from __future__ import annotations

import re

import numpy as np

SYSTEM = "You are an expert on how film audiences react, moment by moment, while watching a film."
EARLIER_WORDS = 600          # how much earlier dialogue is shown


def build_question(earlier, current, labels, seconds=30, watching=False):
    """The text of the question for one window.

    earlier, current: lists of subtitle lines (before the window, and inside it).
    watching: True when the clip itself (picture and sound) is given with the question.
    """
    words, kept = 0, []
    for line in reversed(earlier):
        words += len(line.split())
        if words > EARLIER_WORDS:
            break
        kept.append(line)
    part = f"this {seconds}-second part of the film"
    out = ["You are given " + ("a clip from a film, with its dialogue." if watching else "the dialogue of a film."), "",
           "Dialogue earlier in the film:", *(kept[::-1] or ["(none: the film has just started)"]), "",
           f"Dialogue in {part}:", *(current or ["(nobody speaks)"]), "",
           f"For each emotion below, rate how strongly viewers of the film would feel it during {part}, "
           f"from 0 (not at all) to 9 (very strongly). Rate what the viewers feel, not what the characters feel.",
           "Answer with one line per emotion, in this order, in the form  emotion: digit  and nothing else.", "",
           *labels]
    return "\n".join(out)


def chatml(question, system=SYSTEM):
    """The question in the chat format of the Qwen models, ready for the model to answer."""
    return (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n"
            f"<|im_start|>assistant\n")


def chatml_ids(tokenizer, question, clip_ids=None, system=SYSTEM):
    """Token ids of the question in chat format; with `clip_ids` the clip comes before the question text."""
    if clip_ids is None:
        return tokenizer(chatml(question, system), add_special_tokens=False)["input_ids"]
    head = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n<|vision_bos|>"
    tail = f"<|vision_eos|>{question}<|im_end|>\n<|im_start|>assistant\n"
    return (tokenizer(head, add_special_tokens=False)["input_ids"] + list(clip_ids)
            + tokenizer(tail, add_special_tokens=False)["input_ids"])


def rate(model, tokenizer, question, labels, device="cuda", clip_ids=None, clip_kwargs=None):
    """(n_labels,) ratings from 0 to 9 for one question.

    clip_ids, clip_kwargs: the picture and sound of the window (reelmo.clips.clip_inputs),
    when the model is to watch the clip and not only read its dialogue.

    The answer is written for the model one emotion at a time ("emotion: ") and the model
    only chooses the digit that follows. The rating is the average digit, weighted by how
    likely the model finds each one; the most likely digit is written into the answer
    before the next emotion is asked, as if the model had typed it.
    """
    import torch

    digits = [tokenizer(str(d), add_special_tokens=False)["input_ids"] for d in range(10)]
    if any(len(d) != 1 for d in digits):
        raise ValueError("this tokenizer does not have one token per digit")
    digits = torch.tensor([d[0] for d in digits], device=device)
    values = torch.arange(10, dtype=torch.float32, device=device)
    out, past = np.empty(len(labels)), None
    nxt = chatml_ids(tokenizer, question, clip_ids)
    extra = dict(clip_kwargs or {})
    with torch.no_grad():
        for i, name in enumerate(labels):
            nxt = nxt + tokenizer(("\n" if i else "") + f"{name}: ", add_special_tokens=False)["input_ids"]
            ids = torch.tensor([nxt], device=device)
            if i == 0 and extra:
                extra["attention_mask"] = torch.ones_like(ids)
            res = model(input_ids=ids, past_key_values=past, use_cache=True, **(extra if i == 0 else {}))
            past = res.past_key_values
            p = torch.softmax(res.logits[0, -1].float()[digits], dim=0)
            out[i] = float((p * values).sum())
            nxt = [int(digits[int(p.argmax())])]
    return out
