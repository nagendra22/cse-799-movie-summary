"""Picture and sound of one stretch of a film, decoded with GStreamer, and prepared for Qwen2.5-Omni.

The Hugging Face processor of the model needs torchvision, which is not installed on the
Thor. What it does for a clip is small and is written out here instead: frames are cut
into patches, the sound becomes a Whisper spectrogram, and the question gets one
placeholder token per piece of picture or sound, in 2-second chunks of picture then sound
(the layout the model was trained on for video with its own soundtrack).
"""
from __future__ import annotations

import subprocess

import numpy as np

PATCH, MERGE, TEMPORAL = 14, 2, 2           # the vision encoder's patch sizes
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
SAMPLE_RATE = 16000
POSITIONS_PER_SECOND, SECONDS_PER_CHUNK = 25, 2


def decode_film(path, frames_out, audio_out, fps, width, height, track=0):
    """Decode a whole film once with GStreamer: small RGB frames and 16 kHz mono sound, as raw files.

    (The ffmpeg on the Thor is NVIDIA's cut-down build: it can neither scale nor decode AAC.)
    """
    demux = ["gst-launch-1.0", "-q", "filesrc", f"location={path}", "!", "matroskademux", "name=d"]
    subprocess.run([*demux, f"d.audio_{track}", "!", "queue", "!", "decodebin", "!", "audioconvert", "!",
                    "audioresample", "!", f"audio/x-raw,format=F32LE,channels=1,rate={SAMPLE_RATE}", "!",
                    "filesink", f"location={audio_out}"], check=True)
    subprocess.run([*demux, "d.video_0", "!", "queue", "!", "decodebin", "!", "nvvidconv", "!",
                    "video/x-raw,format=I420", "!", "videorate", "!", f"video/x-raw,framerate={fps}/1", "!",
                    "videoconvert", "!", "videoscale", "method=bilinear", "add-borders=false", "!",
                    f"video/x-raw,format=RGB,width={width},height={height},pixel-aspect-ratio=1/1", "!",
                    "filesink", f"location={frames_out}"], check=True)


def open_film(frames_path, audio_path, width, height):
    """(frames (n, height, width, 3) uint8, sound (n,) float32) of a decoded film, read from disk on demand."""
    return (np.memmap(frames_path, np.uint8, "r").reshape(-1, height, width, 3),
            np.memmap(audio_path, np.float32, "r"))


def cut(frames, audio, start, seconds, fps):
    """The frames and the sound of the stretch [start, start + seconds)."""
    return (np.asarray(frames[int(start * fps):int((start + seconds) * fps)]),
            np.asarray(audio[int(start * SAMPLE_RATE):int((start + seconds) * SAMPLE_RATE)]))


def patchify(frames):
    """Frames -> (patches (n_patches, 3*2*14*14) float32, [grid_t, grid_h, grid_w]).

    Same arithmetic as transformers' Qwen2VLVideoProcessor.patchify; the frames must
    already have a height and width that are multiples of 28.
    """
    v = frames.astype(np.float32) / 255.0
    v = (v - np.array(CLIP_MEAN, np.float32)) / np.array(CLIP_STD, np.float32)
    v = v.transpose(0, 3, 1, 2)                                     # (n, 3, H, W)
    if len(v) % TEMPORAL:
        v = np.concatenate([v, np.repeat(v[-1:], TEMPORAL - len(v) % TEMPORAL, axis=0)])
    n, c, h, w = v.shape
    if h % (PATCH * MERGE) or w % (PATCH * MERGE):
        raise ValueError(f"frame size {w}x{h} is not a multiple of {PATCH * MERGE}")
    gt, gh, gw = n // TEMPORAL, h // PATCH, w // PATCH
    p = v.reshape(gt, TEMPORAL, c, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    p = p.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return np.ascontiguousarray(p.reshape(gt * gh * gw, c * TEMPORAL * PATCH * PATCH)), [gt, gh, gw]


def n_audio_tokens(n_mel_frames):
    """How many tokens the sound encoder makes from a spectrogram of this many frames."""
    n = (n_mel_frames - 1) // 2 + 1
    return (n - 2) // 2 + 1


def chunks(positions, per_chunk):
    """Split increasing positions into runs that fall in [0, c), [c, 2c), ...: (start, end) pairs."""
    out, start, k = [], 0, 1
    for i, p in enumerate(positions):
        if p >= k * per_chunk:
            out.append((start, i))
            start, k = i, k + 1
    out.append((start, len(positions)))
    return out


def interleave(grid, n_audio, seconds_per_grid, video_token, audio_token):
    """The placeholder tokens of one clip: 2 s of picture, 2 s of sound, 2 s of picture, ..."""
    gt, gh, gw = grid
    per_grid = (gh // MERGE) * (gw // MERGE)
    video_pos = np.repeat(np.arange(gt), per_grid) * seconds_per_grid * POSITIONS_PER_SECOND
    per_chunk = int(POSITIONS_PER_SECOND * SECONDS_PER_CHUNK)
    vc, ac = chunks(video_pos, per_chunk), chunks(np.arange(n_audio), per_chunk)
    out = []
    for j in range(max(len(vc), len(ac))):
        if j < len(vc):
            out += [video_token] * (vc[j][1] - vc[j][0])
        if j < len(ac):
            out += [audio_token] * (ac[j][1] - ac[j][0])
    return out


def clip_inputs(frames, audio, fps, feature_extractor, config, device="cuda"):
    """(placeholder token ids, model keyword arguments) for one clip with its own sound.

    The ids go between <|vision_bos|> and <|vision_eos|> in the question:
    <|audio_bos|>, the interleaved picture and sound tokens, <|audio_eos|>.
    """
    import torch

    patches, grid = patchify(frames)
    feats = feature_extractor(audio, sampling_rate=SAMPLE_RATE, padding="max_length",
                              return_attention_mask=True, return_tensors="pt")
    mask = feats["attention_mask"]
    n_audio = n_audio_tokens(int(mask.sum()))
    seconds_per_grid = TEMPORAL / fps
    ids = [config.audio_start_token_id,
           *interleave(grid, n_audio, seconds_per_grid, config.video_token_id, config.audio_token_id),
           config.audio_end_token_id]
    kwargs = dict(pixel_values_videos=torch.from_numpy(patches).to(device, torch.bfloat16),
                  video_grid_thw=torch.tensor([grid], device=device),
                  input_features=feats["input_features"].to(device, torch.bfloat16),
                  feature_attention_mask=mask.to(device),
                  video_second_per_grid=torch.tensor([seconds_per_grid], device=device),
                  use_audio_in_video=True)
    return ids, kwargs
