from fractions import Fraction

import av
import numpy as np
import pytest

from pilot_features.intervals import duration
from pilot_features.media import iter_video, probe_media, read_audio


def make_media(path, *, audio=True, audio_gap=False, offset=0.25, seconds=2):
    with av.open(str(path), "w") as container:
        video = container.add_stream("mpeg4", rate=10)
        video.width, video.height, video.pix_fmt = 64, 64, "yuv420p"
        sound = container.add_stream("pcm_s16le", rate=16000) if audio else None
        if sound is not None:
            sound.layout = "mono"
        for i in range(int(seconds * 10)):
            image = np.full((64, 64, 3), i * 7 % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, 10)
            for packet in video.encode(frame):
                container.mux(packet)
        for packet in video.encode():
            container.mux(packet)
        if sound is not None:
            for index in range(round(offset * 16000), seconds * 16000, 800):
                if audio_gap and 0.9 <= index / 16000 < 1.2:
                    continue
                n = min(800, seconds * 16000 - index)
                samples = (np.sin(2 * np.pi * 200 * np.arange(n) / 16000) * 6000).astype(np.int16)
                frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="s16", layout="mono")
                frame.pts, frame.time_base, frame.sample_rate = index, Fraction(1, 16000), 16000
                for packet in sound.encode(frame):
                    container.mux(packet)
            for packet in sound.encode():
                container.mux(packet)


def test_pts_and_audio_offset_are_preserved(tmp_path):
    path = tmp_path / "offset.mov"
    make_media(path)
    result = probe_media(path)
    assert result["status"] == "pass", result
    assert result["first_audio_minus_video_seconds"] == pytest.approx(0.25, abs=0.001)
    frames = list(iter_video(path))
    assert len(frames) == 20
    assert frames[0][0] == 0
    assert frames[-1][1] == pytest.approx(2)
    wave, sr, valid = read_audio(path)
    assert sr == 16000
    assert valid[0][0] == pytest.approx(0.25)
    assert duration(valid) == pytest.approx(1.75)
    assert np.all(wave[:4000] == 0)


def test_audio_delivery_gap_stays_unobserved(tmp_path):
    # Matroska retains an explicit packet discontinuity; MOV PCM sample tables
    # concatenate these samples and therefore do not contain the source gap.
    path = tmp_path / "gap.mkv"
    make_media(path, audio_gap=True)
    wave, sr, valid = read_audio(path)
    assert len(valid) == 2
    assert valid[0][1] == pytest.approx(0.9)
    assert valid[1][0] == pytest.approx(1.2)
    assert duration(valid) == pytest.approx(1.45)
    assert np.all(wave[round(0.9 * sr):round(1.2 * sr)] == 0)


def test_preview_does_not_invent_stride_exposure(tmp_path):
    path = tmp_path / "preview.mov"
    make_media(path)
    frames = list(iter_video(path, max_seconds=1, stride=2))
    assert len(frames) == 5
    assert duration([[t, end] for t, end, _ in frames]) == pytest.approx(0.5)
    wave, sr, valid = read_audio(path, max_seconds=1)
    assert len(wave) == sr
    assert duration(valid) == pytest.approx(0.75)


def test_missing_audio_and_corrupt_media_fail(tmp_path):
    path = tmp_path / "silent.mov"
    make_media(path, audio=False)
    assert probe_media(path)["status"] == "fail"
    with pytest.raises(ValueError, match="audio"):
        read_audio(path)
    path.write_bytes(b"not a media container")
    assert probe_media(path)["status"] == "fail"


def test_display_rotation_is_applied_without_changing_source_times(tmp_path):
    path = tmp_path / "rotated.mov"
    image = np.zeros((32, 64, 3), dtype=np.uint8)
    image[:, :32, 0] = 240
    image[:, 32:, 2] = 240
    with av.open(str(path), "w") as container:
        video = container.add_stream("mpeg4", rate=10)
        video.width, video.height, video.pix_fmt = 64, 32, "yuv420p"
        video.set_display_rotation(90)
        for i in range(10):
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, 10)
            for packet in video.encode(frame):
                container.mux(packet)
        for packet in video.encode():
            container.mux(packet)
    frames = list(iter_video(path))
    assert len(frames) == 10
    t, end, upright = frames[0]
    assert t == 0 and end == pytest.approx(.1)
    assert upright.shape == (64, 32, 3)
    # Counterclockwise rotation puts the original right blue half on top.
    assert upright[:24, :, 2].mean() > upright[:24, :, 0].mean() + 100
    assert upright[-24:, :, 0].mean() > upright[-24:, :, 2].mean() + 100
    probe = probe_media(path)
    stream = next(s for s in probe["streams"] if s["type"] == "video")
    assert stream["display_width"] == 32 and stream["display_height"] == 64


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("flip", [False, True])
def test_all_eight_encoded_display_orientations(tmp_path, rotation, flip):
    path = tmp_path / "orientation.mov"
    image = np.zeros((32, 64, 3), dtype=np.uint8)
    image[:16, :32] = [240, 0, 0]
    image[:16, 32:] = [0, 240, 0]
    image[16:, :32] = [0, 0, 240]
    image[16:, 32:] = [240, 240, 0]
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 32, "yuv420p"
        stream.set_display_rotation(rotation, hflip=flip)
        frame = av.VideoFrame.from_ndarray(image, format="rgb24")
        frame.pts, frame.time_base = 0, Fraction(1, 10)
        for packet in stream.encode(frame): container.mux(packet)
        for packet in stream.encode(): container.mux(packet)
    transformed = next(iter_video(path))[2]
    expected = np.rot90(image, rotation // 90)
    if flip: expected = np.fliplr(expected)
    assert transformed.shape == expected.shape
    assert np.mean(np.abs(transformed.astype(float) - expected.astype(float))) < 10
