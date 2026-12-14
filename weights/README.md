# Trained weights

The three checkpoints are distributed as release assets (GitHub Releases, tag `v1.0`), not in git.
Download them into this directory and verify with `sha256sum -c SHA256SUMS`.

| file | task | classes | trained |
|---|---|---|---|
| resnet50_pose_v4.pth | position classifier | erect, supine | 2026-06-06 |
| resnet50_erect_v4.pth | erect diagnostic model | free_air, normal, obstruction | 2026-06-06 |
| resnet50_supine_v4.pth | supine diagnostic model | normal, obstruction | 2026-06-06 |

Each file is a `torch.save` dict with keys `model_state`, `class_names`, `epoch`, `val_acc`, `val_macro_f1`, `args`.
Weights are released under CC BY-NC 4.0 (see ../WEIGHTS_LICENSE.md); the code is MIT.
