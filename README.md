# rc-mock-flux3

Reality Check submission (contract v0) wrapping LeRobot's FLUX 3 Action policy (`lerobot==0.7.0`, `lerobot.policies.flux3`).

- Model (submit this link in the dashboard): https://huggingface.co/black-forest-labs/flux-3-action-base
- Entry point: `policy.flux3:Flux3Policy` (see `manifest.json`)
- Weights are loaded only from the read-only mount `/weights` (`RC_WEIGHTS_DIR`); no network access.
- Generic adapter: uses only the instruction, camera images and joint positions; outputs a clipped `joint_delta` and falls back to a zero action on any error.

Self-test: `python3 scripts/selftest.py` (ends with `ALL PASS`).
