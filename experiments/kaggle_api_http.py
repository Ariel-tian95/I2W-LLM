#!/usr/bin/env python3
"""Minimal Kaggle API client using http.client (bypasses broken requests/proxy).

用途：本机 Python requests 走本地代理会失败，但 http.client 直连 api.kaggle.com 正常。
支持：status / files / download / push。

示例：
    python experiments/kaggle_api_http.py status arieltian95/i2w-phase2-smoke
    python experiments/kaggle_api_http.py files arieltian95/i2w-phase2-smoke
    python experiments/kaggle_api_http.py download arieltian95/i2w-phase2-smoke \
        --pattern '^phase2_smoke_out/' --out results/phase2/smoke/out
    python experiments/kaggle_api_http.py push kaggle/phase2_gpu
"""
from __future__ import annotations

import argparse
import base64
import http.client
import json
import re
import ssl
import sys
import time
import urllib.parse
from pathlib import Path

API_HOST = "api.kaggle.com"
USER_AGENT = "kaggle-api/v1.7.0"


def load_creds() -> tuple[str, str]:
    p = Path.home() / ".kaggle" / "kaggle.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    return d["username"], d["key"]


def auth_header() -> str:
    user, key = load_creds()
    return "Basic " + base64.b64encode(f"{user}:{key}".encode()).decode()


def api_post(service: str, method: str, payload: dict, timeout: int = 120) -> dict:
    conn = http.client.HTTPSConnection(API_HOST, 443, timeout=timeout)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
        "Authorization": auth_header(),
    }
    conn.request("POST", f"/v1/{service}/{method}", body=body, headers=headers)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", "replace")
    conn.close()
    if resp.status >= 400:
        raise RuntimeError(f"HTTP {resp.status}: {raw[:1000]}")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        raise RuntimeError(f"非 JSON 响应: {raw[:1000]}")


def parse_ref(ref: str) -> tuple[str, str, str | None]:
    parts = ref.strip("/").split("/")
    if len(parts) < 2:
        raise ValueError("kernel 引用应为 owner/slug 或 owner/slug/version")
    return parts[0], parts[1], parts[2] if len(parts) > 2 else None


def cmd_status(args) -> int:
    owner, slug, version = parse_ref(args.kernel)
    payload = {"userName": owner, "kernelSlug": slug}
    if version:
        payload["versionLabel"] = f"Version {version}"
    resp = api_post("kernels.KernelsApiService", "GetKernelSessionStatus", payload)
    print(json.dumps(resp, ensure_ascii=False, indent=2))
    return 0


def list_output_files(owner: str, slug: str, version: str | None,
                      page_size: int = 200, max_pages: int = 200) -> list[dict]:
    files: list[dict] = []
    token = None
    for _ in range(max_pages):
        payload = {"userName": owner, "kernelSlug": slug, "pageSize": page_size}
        if version:
            payload["versionLabel"] = f"Version {version}"
        if token:
            payload["pageToken"] = token
        resp = api_post("kernels.KernelsApiService", "ListKernelSessionOutput", payload)
        files.extend(resp.get("files", []))
        token = resp.get("nextPageToken")
        if not token:
            break
    return files


def cmd_files(args) -> int:
    owner, slug, version = parse_ref(args.kernel)
    files = list_output_files(owner, slug, version)
    for f in files:
        print(f"{f.get('fileName','?'):80s} {f.get('url','')[:80]}")
    print(f"# {len(files)} files")
    return 0


def _get_url(url: str, timeout: int = 120, retries: int = 5) -> tuple[int, bytes, dict]:
    u = urllib.parse.urlparse(url)
    if u.scheme != "https":
        raise ValueError(f"不支持的 URL: {url}")
    path = u.path + (("?" + u.query) if u.query else "")
    last = None
    for attempt in range(retries):
        try:
            conn = http.client.HTTPSConnection(u.hostname, u.port or 443, timeout=timeout)
            conn.request("GET", path, headers={"User-Agent": USER_AGENT, "Connection": "close"})
            resp = conn.getresponse()
            data = resp.read()
            headers = dict(resp.getheaders())
            conn.close()
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}")
            return resp.status, data, headers
        except Exception as exc:  # noqa: BLE001
            last = exc
            print(f"  [retry {attempt + 1}/{retries}] {type(exc).__name__}: {str(exc)[:120]}")
            time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"下载失败 {url[:100]}: {last}")


def cmd_download(args) -> int:
    owner, slug, version = parse_ref(args.kernel)
    files = list_output_files(owner, slug, version)
    pattern = re.compile(args.pattern) if args.pattern else None
    out = Path(args.out)
    selected = [f for f in files if (pattern.search(f["fileName"]) if pattern else True)]
    print(f"# {len(files)} files, selected {len(selected)}")
    for f in selected:
        name = f["fileName"]
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        status, data, headers = _get_url(f["url"])
        if status != 200:
            print(f"[FAIL] {name}: HTTP {status}")
            continue
        dest.write_bytes(data)
        print(f"[OK] {name} ({len(data)} bytes)")
    return 0


def _read_code(meta: dict, folder: Path) -> str:
    code_path = folder / meta["code_file"]
    body = code_path.read_text(encoding="utf-8")
    if meta.get("kernel_type") == "notebook":
        nb = json.loads(body)
        for cell in nb.get("cells", []):
            if cell.get("cell_type") == "code":
                cell["outputs"] = []
                if isinstance(cell.get("source"), list):
                    cell["source"] = "".join(cell["source"])
        body = json.dumps(nb, ensure_ascii=False)
    return body


def cmd_push(args) -> int:
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType

    folder = Path(args.folder)
    meta = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))
    req = ApiSaveKernelRequest()
    req.id = meta.get("id_no")
    req.slug = meta.get("id")
    req.new_title = meta.get("title")
    req.text = _read_code(meta, folder)
    req.language = meta.get("language", "python")
    req.kernel_type = meta.get("kernel_type", "script")
    req.is_private = bool(meta.get("is_private", True))
    req.enable_gpu = bool(meta.get("enable_gpu", False))
    req.enable_tpu = bool(meta.get("enable_tpu", False))
    req.enable_internet = bool(meta.get("enable_internet", True))
    req.dataset_data_sources = meta.get("dataset_sources", [])
    req.competition_data_sources = meta.get("competition_sources", [])
    req.kernel_data_sources = meta.get("kernel_sources", [])
    req.model_data_sources = meta.get("model_sources", [])
    req.category_ids = meta.get("keywords", [])
    req.docker_image_pinning_type = meta.get("docker_image_pinning_type")
    req.docker_image = meta.get("docker_image")
    if args.timeout:
        req.session_timeout_seconds = int(args.timeout)
    req.machine_shape = args.accelerator or meta.get("machine_shape")
    if args.no_run:
        req.kernel_execution_type = KernelExecutionType.QUICK_SAVE
    else:
        req.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    payload = req.to_dict(req)
    print("payload keys:", sorted(payload))
    resp = api_post("kernels.KernelsApiService", "SaveKernel", payload)
    print(json.dumps(resp, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("status")
    p.add_argument("kernel")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("files")
    p.add_argument("kernel")
    p.set_defaults(func=cmd_files)

    p = sub.add_parser("download")
    p.add_argument("kernel")
    p.add_argument("--pattern", default=None)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("push")
    p.add_argument("folder")
    p.add_argument("--timeout", default=None, help="session_timeout_seconds")
    p.add_argument("--accelerator", default="NvidiaTeslaT4")
    p.add_argument("--no-run", action="store_true")
    p.set_defaults(func=cmd_push)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
