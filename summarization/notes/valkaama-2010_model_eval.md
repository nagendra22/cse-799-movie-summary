# Valkaama: describe-model comparison

Five models described the same 38 clips (`notes/valkaama-2010_eval_clips.txt`),
each with the same prompt and the clip's subtitle text. Outputs are in
`data/work/valkaama-2010/analysis/windows/` (Qwen2.5-Omni) and
`data/work/valkaama-2010/analysis/variants/<variant>/windows/` (the others).

The scores below are one reader's judgement (Claude's) of each description
against the screenplay. They have not been checked by a person against the
video. A half-point difference between two models is within the noise of
that reading.

## Result

| Model | Plot points (of 20) | Time per clip | Whole film (116 clips) | "No change" clips (of 38) | Invalid replies |
|---|---|---|---|---|---|
| Qwen2.5-Omni-7B | 8.0 | 19 s | 38 min (measured) | 7 | 0 |
| WeMM-Video-9B | 16.0 | 24 s | 47 min (measured) | 0 | 0 |
| WeMM-Video-9B, thinking | 17.0 | 125 s | about 4 h (projected) | 0 | 0 |
| WeMM-Video-35B-A3B | 17.0 | 35 s | about 1 h 10 min (projected) | 0 | 0 |
| Qwen3-Omni-30B-A3B-Thinking | 17.0 | 62 s | about 2 h (projected) | 2 | 0 |

- The four newer models are not separated by the checklist: 16 to 17 of 20.
  Qwen2.5-Omni is clearly behind.
- Cost separates them. WeMM-9B without thinking is 1.5 times faster than the
  35B, 2.6 times faster than Qwen3-Omni and 5 times faster than its own
  thinking mode.
- Thinking mode on WeMM-9B fixed three points (chat aliases, Ari named as
  the dead man, who tells whom that Ari is dead) and lost one and a half
  (notebook burning, the agreement to meet in Inari).
- Qwen3-Omni is the only model that got the direction of the keys handover
  right. It is also the only one that invented an outcome on a pivotal clip
  (several people on the ground, "injury or death", after Teemu's attack),
  and one description contains stray Chinese characters.
- No model says that Ari dies after drinking, and none identifies the bottle
  at the end as the poison. No model tracks who is who across clips; that
  problem is unchanged.

Peak memory was not recorded.

## Scoring

1 = event captured with the right people; 0.5 = captured in part, with the
wrong person, or with the person unidentified; 0 = missed.

| # | Plot point | Clip | Qwen2.5 | WeMM-9B | WeMM-9B thinking | WeMM-35B | Qwen3-Omni |
|---|---|---|---|---|---|---|---|
| 1 | Lasse asks to use Runa's laptop and email account | s001_w1 | 0.5 | 1 | 1 | 1 | 0.5 |
| 2 | Runa reads the email about coming home | s004_w1 | 0.5 | 1 | 1 | 1 | 1 |
| 3 | Lasse says he is leaving; Runa is angry | s005_w2 | 0.5 | 1 | 1 | 1 | 1 |
| 4 | Magnus chats as "Lazarus" with "Soulwalker" | s006_w0 | 0.5 | 0.5 | 1 | 1 | 1 |
| 5 | Lasse gives the puppet for Max and leaves | s008_w2 | 0.5 | 1 | 1 | 1 | 1 |
| 6 | Ari gives Magnus his keys and "legacy" | s009_w9 | 0.5 | 0.5 | 0.5 | 0.5 | 1 |
| 7 | Magnus hands Ari the bottle; Ari drinks | s009_w10 | 1 | 1 | 1 | 1 | 1 |
| 8 | Ari dies | s009_w11 | 0 | 0 | 0 | 0 | 0 |
| 9 | Runa learns from the neighbour that Ari is dead | s016_w1 | 0 | 0.5 | 1 | 1 | 1 |
| 10 | Magnus finds the note addressed to him in Ari's flat | s018_w1 | 0.5 | 1 | 1 | 1 | 1 |
| 11 | Magnus tells Lasse that Ari went ahead and sent him | s023_w1 | 0.5 | 1 | 1 | 1 | 1 |
| 12 | Valkaama is described as a community away from civilisation | s025_w3 | 0.5 | 1 | 1 | 1 | 1 |
| 13 | Magnus burns the pages at the campfire | s032_w1, s033_w0 | 0 | 0.5 | 0 | 0 | 0 |
| 14 | Lasse phones Runa; they agree to meet in Inari | s034_w2 | 0.5 | 1 | 0.5 | 1 | 0.5 |
| 15 | Lasse tells Runa that Ari is dead | s036_w2 | 0.5 | 0 | 1 | 0.5 | 0.5 |
| 16 | Teemu: Runa is too weak, Ari was unworthy | s040_w2 | 0.5 | 1 | 1 | 1 | 1 |
| 17 | Lasse calls Magnus a murderer; "last journey" | s041_w0 | 0.5 | 1 | 1 | 1 | 1 |
| 18 | Teemu attacks and is knocked down | s041_w2 | 0 | 1 | 1 | 1 | 0.5 |
| 19 | Runa and Lasse leave; Magnus stays | s042_w1 | 0.5 | 1 | 1 | 1 | 1 |
| 20 | Magnus takes out the small bottle | s042_w2 | 0 | 1 | 1 | 1 | 1 |
| | **Total** | | **8.0** | **16.0** | **17.0** | **17.0** | **17.0** |

Notes on individual scores:

- Point 6: Qwen2.5 and all three WeMM runs have the standing man giving the
  keys to the man in the wheelchair. WeMM-9B thinking also names the man in
  the wheelchair "Lazarus", which is Magnus's alias.
- Point 15: WeMM-35B has the woman telling the man; Qwen3-Omni does not say
  who tells whom; WeMM-9B says the newspaper mentioned Lasse.
- Point 18: Qwen3-Omni has the attack but says several people fall.
- Point 20: all four newer models see "a small yellow object"; none connects
  it to the bottle from point 7.

An earlier interim message gave 7.0, 16.5 and 16.5 for the first three
models. Those were re-read for this table alongside the two new models, and
each moved by half a point to one point.

## Settings

| Variant | Model revision | Thinking | Max new tokens | Mean output tokens |
|---|---|---|---|---|
| (default) | Qwen/Qwen2.5-Omni-7B | no | 512 | 142 |
| wemm-video-9b | ec3dd8cf | no | 512 | 177 |
| wemm-video-9b-thinking | ec3dd8cf | yes | 3072 | 1276 |
| wemm-video-35b-a3b | 71cb9de2 | no | 512 | 188 |
| qwen3-omni-30b-thinking | 2f443cfc | always on | 3072 | 833 |

Qwen3-Omni needed the end-of-turn token passed to `generate` explicitly;
without it replies ran to the token limit.
