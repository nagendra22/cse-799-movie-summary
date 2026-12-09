"""Text features of subtitles from the hidden states of an open language model.

The cues of one movie are read by the model as one running dialogue, one cue per line.
The model only looks backwards, so the numbers for a cue depend on that cue and on the
dialogue before it, never on what comes later. The feature of a cue is the mean hidden
state of its own tokens at one layer.

Long dialogues are read in overlapping pieces (see `pieces`): every token is read with
at least `context` earlier tokens before it (fewer only at the start of the movie).
"""
from __future__ import annotations

import numpy as np


def pieces(n_tokens, context, step):
    """[(a, s, e), ...]: read tokens a..e, keep the hidden states of tokens s..e.

    Consecutive pieces keep consecutive, non-overlapping stretches of `step` tokens, and
    each piece starts `context` tokens before the stretch it keeps (or at token 0).
    """
    if context < 0 or step < 1:
        raise ValueError("context must be >= 0 and step >= 1")
    return [(max(0, s - context), s, min(s + step, n_tokens)) for s in range(0, n_tokens, step)]


def tokenize_cues(tokenizer, texts):
    """(ids, owner): the token ids of the dialogue and, for each token, the index of its cue.

    Each cue is a line of its own; the line break before a cue counts as part of that cue.
    """
    ids, owner = [], []
    for i, text in enumerate(texts):
        piece = tokenizer(("\n" if i else "") + text, add_special_tokens=False)["input_ids"]
        if not piece:
            raise ValueError(f"cue {i} has no tokens: {text!r}")
        ids += piece
        owner += [i] * len(piece)
    return np.array(ids, np.int64), np.array(owner, np.int64)


def embed_cues(model, tokenizer, texts, layer, context, step, device="cuda"):
    """(n_cues, hidden size) float32: mean hidden state at `layer` over the tokens of each cue.

    `model(input_ids=..., output_hidden_states=True)` must return `.hidden_states`, a
    sequence of (1, n_tokens, hidden size) tensors; `layer` indexes that sequence.
    """
    import torch

    if not texts:
        raise ValueError("no cues")
    ids, owner = tokenize_cues(tokenizer, texts)
    total, count = None, np.zeros(len(texts))
    with torch.no_grad():
        for a, s, e in pieces(len(ids), context, step):
            x = torch.from_numpy(ids[a:e])[None].to(device)
            h = model(input_ids=x, output_hidden_states=True).hidden_states[layer][0, s - a:]
            h = h.float().cpu().numpy().astype(np.float64)
            if total is None:
                total = np.zeros((len(texts), h.shape[1]))
            np.add.at(total, owner[s:e], h)
            np.add.at(count, owner[s:e], 1)
    return (total / count[:, None]).astype(np.float32)


def load_language_model(name, device="cuda", revision=None):
    """(model, tokenizer) from the local Hugging Face cache; nothing is downloaded.

    revision: a commit of the model on Hugging Face. When given, exactly that revision is loaded
    and loading fails if it is not in the cache, so features match the ones a model was fitted on.

    For Qwen2.5-Omni only the part that reads text, sound and picture (the "thinker") is
    loaded, not the part that speaks.
    """
    import torch
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(name, local_files_only=True, revision=revision)
    config = transformers.AutoConfig.from_pretrained(name, local_files_only=True, revision=revision)
    cls = (transformers.Qwen2_5OmniThinkerForConditionalGeneration if config.model_type == "qwen2_5_omni"
           else transformers.AutoModelForCausalLM)
    model = cls.from_pretrained(name, local_files_only=True, revision=revision, dtype=torch.bfloat16).to(device).eval()
    return model, tokenizer
