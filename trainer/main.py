"""GD RL Bot eğiticisi.

    python main.py                 # env portu 8765, arayüz 8080
    python main.py --token gizli   # arayüze şifre koy (?token=gizli)
"""
from __future__ import annotations

import argparse
import os
import socket
from pathlib import Path

import torch

from config import Config
from hub import Hub
from web import serve_web


def local_ips() -> list[str]:
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


def main():
    ap = argparse.ArgumentParser(description="GD RL Bot trainer")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--env-port", type=int, default=8765, help="oyunun (mod) bağlandığı port")
    ap.add_argument("--web-port", type=int, default=8080, help="arayüz portu")
    ap.add_argument("--token", default=None, help="arayüz için isteğe bağlı şifre")
    ap.add_argument("--threads", type=int, default=0,
                    help="PyTorch iş parçacığı sayısı (0 = otomatik; Android'de 2, oyuna işlemci kalsın)")
    args = ap.parse_args()
    on_android = "ANDROID_ROOT" in os.environ or os.path.exists("/system/build.prop")

    cfg = Config(Path(__file__).parent / "settings.json", android=on_android)
    hub = Hub(cfg)
    threads = args.threads or (2 if on_android else max(1, (os.cpu_count() or 2) - 1))
    torch.set_num_threads(threads)
    serve_web(hub, args.host, args.web_port, args.token)

    ips = local_ips() or ["<PC-IP>"]
    tok = f"?token={args.token}" if args.token else ""
    print("=" * 64)
    if on_android:
        print(f" Android algılandı: telefon ayarları varsayılan, {threads} iş parçacığı. Aynı telefonda GD -> Trainer IP = 127.0.0.1")
    print(f" PC arayüzü     : http://127.0.0.1:{args.web_port}/desktop{tok}")
    for ip in ips:
        print(f" Telefon arayüzü: http://{ip}:{args.web_port}/mobile{tok}")
    print(f" Mod ayarı (PC'de GD)     : Trainer IP = 127.0.0.1, port = {args.env_port}")
    print(f" Mod ayarı (telefonda GD) : Trainer IP = {ips[0]}, port = {args.env_port}")
    print("=" * 64)
    try:
        hub.serve_envs(args.host, args.env_port)
    except KeyboardInterrupt:
        if hub.agent is not None:
            hub.save_model("autosave")
            print("autosave kaydedildi.")


if __name__ == "__main__":
    main()
