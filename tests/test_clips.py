from src import clips
from src.subtitles import Cue

CC = {"fps": 1, "short_side_px": 448, "audio_rate_hz": 16000, "audio_channels": 1,
      "video_crf": 20, "audio_bitrate": "48k"}


def test_clip_size_corrects_non_square_pixels():
    assert clips.clip_size(1440, 1080, "4:3", 448) == (796, 448)
    assert clips.clip_size(1920, 1080, "1:1", 448) == (796, 448)
    assert clips.clip_size(640, 480, None, 448) == (598, 448)
    assert clips.clip_size(480, 640, "1:1", 448) == (448, 598)


def test_cues_are_assigned_by_midpoint_with_clip_relative_times():
    cues = [Cue(0, 9.0, 10.5, "before"), Cue(1, 9.8, 11.0, "straddles in"), Cue(2, 30.0, 32.0, "inside"),
            Cue(3, 59.5, 61.0, "straddles out")]
    got = clips.cues_in_window(cues, 10.0, 60.0)
    assert [c["text"] for c in got] == ["straddles in", "inside"]
    assert got[0]["t"] == 0.0 and got[1]["t"] == 20.0


def test_ffmpeg_command_seeks_and_uses_the_chosen_audio_track(tmp_path):
    cmd = clips.ffmpeg_command("ffmpeg", tmp_path / "in.mkv", tmp_path / "out.mp4", 12.5, 72.5, (796, 448), 2, CC)
    assert cmd[cmd.index("-ss") + 1] == "12.500" and cmd[cmd.index("-t") + 1] == "60.000"
    assert cmd.index("-ss") < cmd.index("-i")
    assert "0:a:2" in cmd and "fps=1,scale=796:448,setsar=1" in cmd


def test_clip_problems_flags_wrong_length_and_missing_audio():
    ok = {"window_id": "w0", "start": 0.0, "end": 60.0, "video_duration": 60.0, "audio_duration": 59.9}
    short = {"window_id": "w1", "start": 0.0, "end": 60.0, "video_duration": 40.0, "audio_duration": 59.9}
    silent = {"window_id": "w2", "start": 0.0, "end": 60.0, "video_duration": 60.0}
    assert clips.clip_problems([ok], CC) == []
    assert len(clips.clip_problems([short, silent], CC)) == 2
