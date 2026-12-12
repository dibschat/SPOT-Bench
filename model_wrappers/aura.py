"""Replay SPOT-Bench videos through AURA 2.0's released visual/text stage."""

from __future__ import annotations

import ast
from collections import deque
import importlib
import math
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

from .base_model import ModelStreaming


DEFAULT_MODEL_PATH = "aurateam/AURA_2"
ARCHITECTURE = "AuraQwen3_5ForConditionalGeneration"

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


def _load_release(source: Path):
    import regex
    import yaml
    from vllm.multimodal.processing import processor

    omni = source / "vllm_omni"
    prompt_path = omni / "model_executor/stage_input_processors/aura_omni.py"
    if not prompt_path.is_file():
        raise FileNotFoundError(f"AURA_ROOT must point to the Aura2.0 release checkout: {source}")

    for name in (
        "vllm_omni",
        "vllm_omni.model_executor",
        "vllm_omni.model_executor.models",
        "vllm_omni.model_executor.models.aura_omni",
        "vllm_omni.model_executor.models.aura_omni.duplex",
    ):
        package = ModuleType(name)
        package.__path__ = [str(source.joinpath(*name.split(".")))]
        sys.modules[name] = package

    if not hasattr(processor, "MultiModalProcessingResult"):
        processor.MultiModalProcessingResult = processor.MultiModalProcessingInfo
    model_module = importlib.import_module("vllm_omni.model_executor.models.aura_omni.qwen3_5")

    names = {
        "DEFAULT_AURA_V2_SYSTEM_PROMPT", "AURA_V2_EMPTY_THINK_PREFIX", "RESPOND_TEXT",
        "_aura_prompt", "_vision_placeholder", "_strip_assistant_text",
    }
    helpers = {}
    for node in ast.parse(prompt_path.read_text(encoding="utf-8")).body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        if name in names:
            helpers[name] = node
    if helpers.keys() != names:
        raise ValueError(f"AURA prompt helpers missing from {prompt_path}: {sorted(names - helpers.keys())}")
    scope = {"Any": Any, "re": regex}
    program = ast.Module(body=list(helpers.values()), type_ignores=[])
    exec(compile(program, str(prompt_path), "exec"), scope)

    deployment = yaml.safe_load((omni / "deploy/aura_omni_1gpu.yaml").read_text(encoding="utf-8"))
    stage = next(config for config in deployment["stages"] if config["stage_id"] == 1)
    return getattr(model_module, ARCHITECTURE), stage, scope


def _native_clip(reader, frame_times, second, duration):
    import cv2
    import numpy as np

    times = [time for time in (second, second + 0.5) if time < duration]
    indices = [max(0, int(frame_times[:, 0].searchsorted(time, side="right")) - 1) for time in times]
    frames = reader.get_batch(indices).asnumpy()
    height, width = frames.shape[1:3]
    scale = min(1.0, 720 / max(height, width))
    resized = []
    for frame in frames:
        if scale < 1:
            frame = cv2.resize(frame, (round(width * scale), round(height * scale)),
                               interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ok:
            raise RuntimeError("Could not encode frame")
        resized.append(cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
    if len(resized) == 1:
        resized.append(resized[0])
    return np.stack(resized), {
        "fps": 2.0, "duration": 1.0, "total_num_frames": 2,
        "frames_indices": [0, 1], "video_backend": "opencv", "do_sample_frames": False,
    }


class AURA2(ModelStreaming):
    def __init__(self, args):
        super().__init__(stream_fps=2)
        source = os.environ.get("AURA_ROOT")
        if not source:
            raise ValueError("Set AURA_ROOT to the Aura2.0 release checkout")
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

        import cv2
        from decord import VideoReader
        from vllm import LLM, ModelRegistry, SamplingParams

        model_cls, stage, self._helpers = _load_release(Path(source).expanduser().resolve())
        from vllm_omni.model_executor.models.aura_omni.control_tokens import AURA_V2
        from vllm_omni.model_executor.models.aura_omni.duplex.history import SessionHistory
        from vllm_omni.model_executor.models.aura_omni.video_timeline import VIDEO_START_SECONDS_KEY

        cv2.setNumThreads(1)
        self._video_reader = VideoReader
        self._session_history = SessionHistory
        self._timeline_key = VIDEO_START_SECONDS_KEY
        self._control_tokens = AURA_V2
        ModelRegistry.register_model(ARCHITECTURE, model_cls)
        self._engine = LLM(
            model=getattr(args, "model_path", None) or DEFAULT_MODEL_PATH,
            hf_overrides={"architectures": [ARCHITECTURE]},
            trust_remote_code=True,
            dtype="bfloat16",
            generation_config="vllm",
            max_model_len=stage["max_model_len"],
            max_num_batched_tokens=stage["max_num_batched_tokens"],
            max_num_seqs=stage["max_num_seqs"],
            gpu_memory_utilization=0.9,
            enable_prefix_caching=stage["enable_prefix_caching"],
            mamba_cache_mode="align",
            async_scheduling=stage["async_scheduling"],
            attention_backend="FLASH_ATTN",
            gdn_prefill_backend="triton",
            logits_processors=stage["logits_processors"],
            limit_mm_per_prompt={"image": 0, "video": 45},
            enforce_eager=False,
        )
        sampling = dict(
            stage["default_sampling_params"],
            extra_args={"aura_mode": "streaming"},
            skip_special_tokens=False,
            include_stop_str_in_output=True,
        )
        self._open_sampling = SamplingParams(**sampling)
        self._detection_sampling = SamplingParams(**dict(sampling, temperature=0.0))

    def inference(self, video_path: str, turns: list[dict]) -> list[dict]:
        task = (self._active_task or "").lower()
        sampling = self._detection_sampling if task in {"abd", "pnr"} else self._open_sampling
        asks = deque(sorted(
            (
                (float(turn["ask_time"]), f"Q{index}", turn["question"])
                for index, turn in enumerate(_task_turns(task, turns), start=1)
            ),
            key=lambda ask: ask[0],
        ))
        reader = self._video_reader(video_path, num_threads=2)
        frame_times = reader.get_frame_timestamp(list(range(len(reader))))
        duration = float(frame_times[-1][1])
        video_id = Path(video_path).stem
        history = self._session_history(video_id)
        events = []
        active = None

        for second in range(math.ceil(duration)):
            arrived = []
            while asks and asks[0][0] <= second:
                ask_time, active, question = asks.popleft()
                events.append({"time": ask_time, "type": "question", "turn_id": active, "value": question})
                arrived.append(question)
            query = "\n".join(arrived)
            clip = _native_clip(reader, frame_times, second, duration)
            history.begin_user_turn(query, clip, video_duration=1.0, turn_key=str(second))
            starts = history.retained_video_starts() + [history.pending_video_start_seconds]
            prompt = {
                "prompt": self._helpers["_aura_prompt"](
                    self._helpers["DEFAULT_AURA_V2_SYSTEM_PROMPT"], query, {"video": [clip]},
                    history_prefix=history.render_prefix(think_prefix=True), two_token=True,
                ),
                "multi_modal_data": {"video": history.retained_videos() + [clip]},
                "multi_modal_uuids": {"video": [f"{video_id}:{start}" for start in starts]},
                "mm_processor_kwargs": {self._timeline_key: starts},
            }
            result = self._engine.generate([prompt], sampling, use_tqdm=False)[0].outputs[0]
            raw, tokens = result.text, list(result.token_ids)
            if not tokens or tokens[0] not in (self._control_tokens.silent_id, self._control_tokens.respond_id):
                raise RuntimeError(f"{video_id} second {second}: missing native control token: {tokens[:4]}")
            history.commit_turn(raw)
            if tokens[0] == self._control_tokens.respond_id and active is not None:
                body = self._helpers["_strip_assistant_text"](raw)
                if body:
                    events.append({
                        "time": min(second + 1, duration), "type": "response", "turn_id": active,
                        "value": body, "raw_text": raw,
                    })
        return events
