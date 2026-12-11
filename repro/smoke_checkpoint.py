#!/usr/bin/env python3
"""不依赖图片和数据集的最小自检：官方代码 + 官方权重能否独立跑通。

检查项
------
1. 从 `vendor/context-i2w/` 导入官方模型（不联网）
2. 用 `checkpoint["state_dict"]` 直接构造 CLIP（0 缺 0 多）
3. 用 `checkpoint["state_dict_img2text"]` 装适配器（0 缺 0 多）
4. 离线分词器能编码 `<|replace|>`（id = vocab_size - 3 = 49405）
5. 用一张合成图跑一次 composed 前向，输出 (B, 768)

用法
----
    python repro/smoke_checkpoint.py
    python repro/smoke_checkpoint.py --device cuda
    python repro/smoke_checkpoint.py --repo vendor/context-i2w \
        --checkpoint checkpoints/context_i2w/epoch_30.pt
"""
from __future__ import annotations

import argparse
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _shim_pkg_resources() -> None:
    """third_party/open_clip/clip.py 里有 `from pkg_resources import packaging`。

    新版 setuptools 不再暴露 packaging 属性，这里补一个，不降级 setuptools。
    """
    try:
        from pkg_resources import packaging  # noqa: F401
        import packaging.version  # noqa: F401
        return
    except Exception:  # noqa: BLE001
        pass

    import packaging
    import packaging.version  # noqa: F401

    try:
        import pkg_resources as _pr
        _pr.packaging = packaging
    except ImportError:
        shim = types.ModuleType("pkg_resources")
        shim.packaging = packaging
        sys.modules["pkg_resources"] = shim


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=str(ROOT / "vendor" / "context-i2w"), help="官方代码根目录")
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "context_i2w" / "epoch_30.pt"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--middle-dim", type=int, default=512)
    ap.add_argument("--n-layer", type=int, default=2)
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    ckpt_path = Path(args.checkpoint).resolve()
    if not (repo / "model" / "model.py").is_file():
        print(f"[FAIL] 找不到官方代码: {repo / 'model' / 'model.py'}")
        return 2
    if not ckpt_path.is_file():
        print(f"[FAIL] 找不到权重: {ckpt_path}")
        return 2

    sys.path[:0] = [str(repo), str(repo / "src")]
    _shim_pkg_resources()

    import torch
    from PIL import Image
    from model.clip import _transform
    from model.model import IM2TEXT_OWM_Attn, build_model
    from third_party.open_clip.clip import tokenize

    device = torch.device(args.device)
    print(f"[1/5] 代码={repo}")
    print(f"      权重={ckpt_path} ({ckpt_path.stat().st_size / 1e9:.2f} GB)")

    t = time.time()
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")
    for key in ("state_dict", "state_dict_img2text"):
        if key not in ckpt:
            print(f"[FAIL] 检查点缺少官方键 {key!r}")
            return 2
    print(f"[2/5] 权重加载 {time.time() - t:.1f}s | epoch={ckpt.get('epoch')}")

    def strip_module(state: dict) -> dict:
        if state and next(iter(state)).startswith("module."):
            return {k[len("module."):]: v for k, v in state.items()}
        return state

    t = time.time()
    model = build_model(dict(strip_module(dict(ckpt["state_dict"])))).float().to(device).eval()
    print(f"[3/5] CLIP 构造 {time.time() - t:.1f}s | vision_width={model.vision_width} "
          f"embed_dim={model.embed_dim} context={model.positional_embedding.shape[0]} "
          f"vocab={model.token_embedding.weight.shape[0]}")

    adapter = IM2TEXT_OWM_Attn(
        transformer_width=model.transformer_width,
        vision_width=model.vision_width,
        embed_dim=model.embed_dim,
        middle_dim=args.middle_dim,
        output_dim=model.token_embedding.weight.shape[1],
        n_layer=args.n_layer,
    ).to(device)
    result = adapter.load_state_dict(strip_module(dict(ckpt["state_dict_img2text"])))
    adapter.eval()
    print(f"[4/5] 适配器装载 | missing={len(result.missing_keys)} unexpected={len(result.unexpected_keys)} "
          f"| local_gate={float(adapter.local_gate):.6f} (tanh={float(torch.tanh(adapter.local_gate)):.6f})")
    if result.missing_keys or result.unexpected_keys:
        print("      missing:", result.missing_keys[:10])
        print("      unexpected:", result.unexpected_keys[:10])

    replace_id = int(tokenize(["<|replace|>"])[0, 1].item())
    tf = _transform(model.visual.input_resolution, is_train=False)
    image = tf(Image.new("RGB", (224, 224), (120, 30, 40))).unsqueeze(0).to(device)
    texts = ["a photo of <|replace|> , blue and red", "a photo of <|replace|> , short and long"]
    tokens = tokenize(texts).to(device)
    t = time.time()
    with torch.inference_mode():
        text_cls = model.encode_text(tokens)
        img_tokens = model.encode_image_tokens(image)
        pseudo = adapter(text_cls, img_tokens)
        composed = model.encode_text_img_retrieval(tokens, pseudo, split_ind=replace_id, repeat=False)
    print(f"[5/5] composed 前向 {time.time() - t:.1f}s | shape={tuple(composed.shape)} "
          f"| replace_id={replace_id}")
    ok = tuple(composed.shape) == (len(texts), 768) and replace_id == model.token_embedding.weight.shape[0] - 3
    print("[OK] 独立自检通过" if ok else "[FAIL] 输出形状或 replace_id 不符")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
