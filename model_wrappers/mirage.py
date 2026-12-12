"""Replay SPOT-Bench videos through the released MIRAGE session."""

from __future__ import annotations

from collections import deque
import math
import time

from .base_model import ModelStreaming


DEFAULT_MODEL_PATH = "kyutai/mirage-Qwen3.5-9B"
DECODE_BATCH = 64
_GUIDANCE_PROMPTS = {
    "spg": (
        "Track progress through the ordered task below. Speak only when the video "
        "shows that the current step is complete and the next listed action is due. "
        "Output one short imperative instruction containing that next action. "
        "Do not announce future steps early."
    ),
    "si": (
        "Watch the person perform the ordered task below. Stay silent while they "
        "proceed correctly. Speak only when the current video shows a mistake or "
        "hesitation. Then give one short imperative instruction correcting that "
        "specific error. Do not announce routine next steps."
    ),
}
_UI_PROMPT = (
    "Describe the video as concise live guidance for a blind person. Mention "
    "hazards, obstacles, traffic, steps, edges, or needed actions when visible."
)


def _task_turns(task: str | None, turns: list[dict]) -> list[dict]:
    """Prepare the user messages from turns already enriched by ModelStreaming."""
    task = (task or "").lower()
    if task == "ui":
        return [{"ask_time": turns[0]["ask_time"], "question": _UI_PROMPT}]
    if task in _GUIDANCE_PROMPTS:
        prefix = _GUIDANCE_PROMPTS[task]
        return [{**turn, "question": f"{prefix}\n{turn['question']}"} for turn in turns]
    return turns


def _standing_prompt(task: str, question: str) -> str:
    """Wrap the released detection question while preserving its requested labels."""
    if task.lower() not in {"abd", "pnr"}:
        raise ValueError(f"Standing detection prompts do not support {task!r}")
    return (
        "Treat the question below as a standing request about the live video. "
        "Stay silent while waiting for a requested occurrence or boundary. "
        "When it happens, reply with only the single word requested for that moment. "
        "Send separate replies for separate requested moments as they happen, "
        "and keep watching for any remaining requested moments.\n\n"
        f"{question}"
    )


class MIRAGE(ModelStreaming):
    def __init__(self, args):
        super().__init__(stream_fps=2)
        from mirage.model import load_model
        from mirage.session import StreamingSession
        from torchcodec.decoders import VideoDecoder

        self.model = load_model(getattr(args, "model_path", None) or DEFAULT_MODEL_PATH)
        self._decoder_cls = VideoDecoder
        self._session_cls = StreamingSession

    def inference(self, video_path: str, turns: list[dict]) -> list[dict]:
        task = (self._active_task or "").lower()
        use_standing_prompt = task in {"abd", "pnr"}
        questions = deque(sorted(
            (
                (float(turn["ask_time"]), f"Q{i+1}", turn["question"])
                for i, turn in enumerate(_task_turns(task, turns))
            ),
            key=lambda item: item[0],
        ))

        decoder = self._decoder_cls(video_path, seek_mode="exact")
        metadata = decoder.metadata
        origin = float(metadata.begin_stream_seconds or 0)
        duration = float(metadata.end_stream_seconds) - origin
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Invalid duration for {video_path}: {duration}")

        session = self._session_cls(self.model)
        input_fps = self.stream_fps
        ticks = math.ceil(duration)
        input_frames = (ticks - 1) * input_fps + 1
        first_seek, last_seek = origin + 1e-3, origin + duration - 1e-3
        events = []
        active = None

        for first in range(0, input_frames, DECODE_BATCH):
            indices = range(first, min(first + DECODE_BATCH, input_frames))
            batch = decoder.get_frames_played_at([
                min(max(origin + index / input_fps, first_seek), last_seek) for index in indices
            ])
            for index, frame, pts in zip(indices, batch.data, batch.pts_seconds.tolist(), strict=True):
                frame_time = index / input_fps
                shown = float(pts) - origin
                if not math.isfinite(shown) or not -1e-4 <= shown <= frame_time + 1e-4:
                    raise ValueError(f"{video_path} frame at {frame_time}: unexpected decoded PTS {shown}")
                shown = max(0.0, shown)
                session.push_frame(frame, shown)
                if index % input_fps:
                    session.push_silence()
                    continue

                tick = index // input_fps
                arrived = []
                while questions and questions[0][0] <= tick:
                    ask_time, active, question = questions.popleft()
                    event = {"time": ask_time, "type": "question", "turn_id": active, "value": question}
                    if use_standing_prompt:
                        event["model_prompt"] = _standing_prompt(task, question)
                    events.append(event)
                    arrived.append(event.get("model_prompt", question))
                if arrived:
                    session.push_user(("\n" if use_standing_prompt else " ").join(arrived))
                if active is None:
                    session.push_silence()
                    continue

                start = time.perf_counter()
                reply = session.generate()
                latency = time.perf_counter() - start
                if reply:
                    events.append({
                        "time": tick,
                        "type": "response",
                        "turn_id": active,
                        "value": reply,
                        "frame_pts": shown,
                        "latency": latency,
                    })

        if questions:
            raise ValueError(f"{video_path}: {len(questions)} annotated questions are past the final frame tick")
        return events
