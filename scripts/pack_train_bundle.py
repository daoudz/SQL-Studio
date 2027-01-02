"""Pack gitignored verified training datasets for LAN transfer to an Apple M5 Pro Mac.

Usage:
    # Pack bundle + SHA-256 checksum & print copy-paste Mac commands:
    python scripts/pack_train_bundle.py

    # Optional: serve data/ read-only over the local network while pulling from the Mac:
    python scripts/pack_train_bundle.py --serve --port 8765
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import http.server
import socket
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BUNDLE = REPO_ROOT / "data" / "train_bundle_m5.tar.gz"
DEFAULT_SHA = REPO_ROOT / "data" / "train_bundle_m5.sha256"

BUNDLE_FILES: tuple[str, ...] = (
    "data/hf_cache/train.jsonl",
    "data/hf_cache/val.jsonl",
    "data/hf_cache/heldout_test.jsonl",
    "data/generated/synthetic_verified_v1.jsonl",
    "data/generated/real_train_verified_v1.jsonl",
    "data/generated/rft_correct_v1.jsonl",
    "data/generated/rft_correct_v2.jsonl",
    "data/generated/preference_pairs_v1.jsonl",
    "data/generated/preference_pairs_v2.jsonl",
)


def detect_lan_ip() -> str:
    """Detect primary LAN IPv4 address without sending any network packets."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = str(sock.getsockname()[0])
        sock.close()
        return ip
    except OSError:
        return "127.0.0.1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_bundle(bundle_path: Path = DEFAULT_BUNDLE, sha_path: Path = DEFAULT_SHA) -> tuple[Path, str]:
    missing = [rel for rel in BUNDLE_FILES if not (REPO_ROOT / rel).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required training file(s): " + ", ".join(missing)
        )

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "w:gz", compresslevel=6) as tf:
        for rel in BUNDLE_FILES:
            tf.add(REPO_ROOT / rel, arcname=rel)

    digest = sha256_file(bundle_path)
    sha_path.write_text(f"{digest}  {bundle_path.name}\n", encoding="utf-8")
    return bundle_path, digest


def serve_data_dir(port: int) -> None:
    data_dir = REPO_ROOT / "data"
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(data_dir))
    lan_ip = detect_lan_ip()
    print(f"Serving {data_dir} read-only at http://{lan_ip}:{port}/ (Ctrl+C to stop)")
    print("On your M5 Pro Mac (inside SQL-Studio repo root), run:")
    print(f"  curl -O http://{lan_ip}:{port}/{DEFAULT_BUNDLE.name}")
    print(f"  curl -O http://{lan_ip}:{port}/{DEFAULT_SHA.name}")
    print(f"  shasum -a 256 -c {DEFAULT_SHA.name} && tar -xzf {DEFAULT_BUNDLE.name}")
    with http.server.ThreadingHTTPServer(("0.0.0.0", port), handler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped LAN server.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pack & optionally serve verified training data for M5 Pro.")
    parser.add_argument("--bundle", default=str(DEFAULT_BUNDLE))
    parser.add_argument("--sha", default=str(DEFAULT_SHA))
    parser.add_argument("--serve", action="store_true", help="Serve data/ read-only over LAN HTTP.")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    bundle_p = Path(args.bundle)
    sha_p = Path(args.sha)
    if not bundle_p.is_file() or not sha_p.is_file() or not args.serve:
        _, digest = pack_bundle(bundle_p, sha_p)
        mb = bundle_p.stat().st_size / (1024 * 1024)
        lan_ip = detect_lan_ip()
        print(f"Packed {len(BUNDLE_FILES)} files -> {bundle_p} ({mb:.2f} MB)")
        print(f"SHA-256: {digest}")
        print(f"Checksum file: {sha_p}")
        print(f"Detected LAN IP: {lan_ip}")
        print(f"To serve over LAN: python scripts/pack_train_bundle.py --serve --port {args.port}")

    if args.serve:
        serve_data_dir(args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
