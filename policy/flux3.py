"""LeRobot FLUX 3 Action (``flux3``, lerobot==0.7.0) behind the reality-check Policy contract.

Weights: the Hugging Face snapshot of black-forest-labs/flux-3-action-base, mounted read-only at
RC_WEIGHTS_DIR (/weights): config.json, flux-3-action-base.safetensors, video_vae.safetensors and
text_encoder/. Nothing is fetched from the network (HF_HUB_OFFLINE is forced on).

The adapter is generic: it only uses the observation fields (instruction, camera images,
proprio.joint_pos). Camera frames are mapped onto the checkpoint's image features (from its
config), the instruction becomes ``task``, and joint positions become ``observation.state``.
The first predicted action row is translated to:

    {"type": "joint_delta", "values": [6 floats in [-0.05, 0.05]], "gripper": float in [0, 1]}

Any failure in act() returns a safe zero action.
"""
from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Any

try:
    from rc_sdk.policy import Policy  # shipped by the judged image
except ImportError:  # local checkout: use the vendored ./rc_sdk/rc_sdk package
    import sys

    sys.modules.pop("rc_sdk", None)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rc_sdk"))
    from rc_sdk.policy import Policy

MAX_JOINT_DELTA = 0.05
STATE_KEY = "observation.state"
IMAGE_PREFIX = "observation.images."
CAMERA_ORDER = ("wrist", "left", "right")
FRAME_HW = (360, 640)
FALLBACK_INSTRUCTION = "move the arm"


def weights_dir() -> Path:
    """The runner exports RC_WEIGHTS_DIR=/weights; load only from there."""
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


def zero_action() -> dict[str, Any]:
    return {"type": "joint_delta", "values": [0.0] * 6, "gripper": 0.0}


def _finite(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    return v if v == v and abs(v) != float("inf") else 0.0


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _joint_pos(obs: dict[str, Any]) -> list[float]:
    proprio = obs.get("proprio") if isinstance(obs.get("proprio"), dict) else {}
    raw = proprio.get("joint_pos")
    return [_finite(x) for x in raw] if isinstance(raw, (list, tuple)) else []


def _instruction(obs: dict[str, Any]) -> str:
    text = obs.get("instruction")
    return text if isinstance(text, str) and text.strip() else FALLBACK_INSTRUCTION


def _camera_payloads(obs: dict[str, Any]) -> dict[str, str]:
    images = obs.get("images")
    if not isinstance(images, dict):
        return {}
    return {k: v for k, v in images.items() if isinstance(v, str) and v}


def to_joint_delta(vector: list[float]) -> dict[str, Any]:
    """First 6 numbers -> clipped joint deltas; a 7th number (if any) -> gripper in [0, 1]."""
    vals = [_finite(v) for v in vector]
    vals += [0.0] * max(0, 6 - len(vals))
    return {
        "type": "joint_delta",
        "values": [_clip(v, -MAX_JOINT_DELTA, MAX_JOINT_DELTA) for v in vals[:6]],
        "gripper": _clip(vals[6], 0.0, 1.0) if len(vals) > 6 else 0.0,
    }


class Flux3Policy(Policy):
    """FLUX 3 Action (lerobot.policies.flux3.Flux3Policy) behind the contract."""

    def load(self) -> None:
        # Heavy imports stay here so `import policy.flux3` works without torch / lerobot.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.flux3.modeling_flux3 import Flux3Policy as LeRobotFlux3

        root = weights_dir()
        if not (root / "config.json").is_file():
            raise RuntimeError(f"{root}/config.json is missing: mount the flux-3-action-base snapshot")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        config = PreTrainedConfig.from_pretrained(str(root))
        config.device = device
        # Point the frozen components at the mounted snapshot instead of the Hub ids.
        if (root / "video_vae.safetensors").is_file():
            config.video_vae_id = str(root / "video_vae.safetensors")
        if (root / "text_encoder").is_dir():
            config.text_encoder_id = str(root / "text_encoder")
        trunk = root / "flux-3-action-base.safetensors"
        if trunk.is_file() and hasattr(config, "trunk_weights"):
            config.trunk_weights = str(trunk)
        print(f"[flux3] loading FLUX 3 Action from {root} on {device}", flush=True)
        self.torch = torch
        self.policy = LeRobotFlux3.from_pretrained(str(root), config=config)
        self.policy.to(device)
        self.policy.eval()
        self.device = device
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            pretrained_path=str(root),
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        features = getattr(self.policy.config, "input_features", None) or {}
        self.image_keys = sorted(k for k in features if k.startswith(IMAGE_PREFIX))
        state = features.get(STATE_KEY)
        shape = getattr(state, "shape", None) or (6,)
        self.state_dim = int(shape[-1])
        self.policy.reset()
        self._episode: Any = None
        print(f"[flux3] ready: images={self.image_keys} state_dim={self.state_dim}", flush=True)

    # ------------------------------------------------------------------ observation mapping
    def _decode(self, payload: str | None):
        torch = self.torch
        if payload:
            try:
                import numpy as np
                from PIL import Image

                img = Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")
                arr = np.asarray(img, dtype=np.float32) / 255.0
                return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
            except Exception:
                pass
        return torch.zeros(3, *FRAME_HW, dtype=torch.float32)

    def _images(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Match checkpoint image slots to obs cameras by name, then fill the rest in camera order."""
        payloads = _camera_payloads(obs)
        ordered = [c for c in CAMERA_ORDER if c in payloads] + sorted(c for c in payloads if c not in CAMERA_ORDER)
        used: set[str] = set()
        chosen: dict[str, str | None] = {}
        for key in self.image_keys:
            slot = key[len(IMAGE_PREFIX):].lower()
            match = next((c for c in ordered if c not in used and (c.lower() in slot or slot in c.lower())), None)
            if match:
                used.add(match)
            chosen[key] = match
        for key in self.image_keys:
            if chosen[key] is None:
                chosen[key] = next((c for c in ordered if c not in used), None)
                if chosen[key]:
                    used.add(chosen[key])
        return {key: self._decode(payloads.get(cam) if cam else None) for key, cam in chosen.items()}

    def _batch(self, obs: dict[str, Any]) -> dict[str, Any]:
        torch = self.torch
        joints = _joint_pos(obs)[: self.state_dim]
        joints += [0.0] * (self.state_dim - len(joints))
        batch: dict[str, Any] = {STATE_KEY: torch.tensor(joints, dtype=torch.float32)}
        batch.update(self._images(obs))
        batch["task"] = _instruction(obs)
        return batch

    # ------------------------------------------------------------------ act
    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        try:
            episode = obs.get("episode_id")
            if episode != self._episode:
                self._episode = episode
                self.policy.reset()
                for proc in (self.preprocess, self.postprocess):
                    if hasattr(proc, "reset"):
                        proc.reset()
            torch = self.torch
            with torch.inference_mode():
                batch = self.preprocess(self._batch(obs))
                action = self.policy.select_action(batch)
                action = self.postprocess(action)
            if isinstance(action, dict):
                action = action.get("action")
            vec = torch.as_tensor(action).detach().float().cpu()
            while vec.ndim > 1:
                vec = vec[0]
            target = vec.reshape(-1).tolist()
            # The model emits absolute joint commands; the contract wants a per-step delta.
            joints = _joint_pos(obs)
            n = min(6, len(joints), len(target))
            delta = [target[i] - joints[i] for i in range(n)] + target[n:6]
            return to_joint_delta(delta + target[6:7])
        except Exception as exc:  # safe fallback: never crash the episode
            print(f"[flux3] act failed, zero action: {type(exc).__name__}: {exc}", flush=True)
            return zero_action()
