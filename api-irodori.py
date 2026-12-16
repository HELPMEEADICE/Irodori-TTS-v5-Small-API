import os
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from api.config import isolate, settings


def main():
    isolate()
    cfg = settings()
    s = cfg["server"]
    # CUDA handles and cuDNN execution plans can be thread-local. Load, warm
    # and run on the same thread, and drain running work before a restart.
    with socket.socket() as sock, ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts") as worker:
        try:
            sock.bind((s["host"], s["port"]))
        except OSError as error:
            sys.exit(f"无法绑定 {s['host']}:{s['port']}，请检查端口占用或使用 -p 更改端口。{error}")
        print(f"加载本地模型，服务地址 http://{s['host']}:{s['port']}")
        import uvicorn
        from api.inference import Engine
        from api.server import create_app
        engine = worker.submit(Engine, cfg).result()
        app = create_app(engine, cfg, worker=worker)
        server = uvicorn.Server(uvicorn.Config(app, host=s["host"], port=s["port"],
                                                workers=1, log_level=s["log_level"],
                                                proxy_headers=False, access_log=False))
        def control(command):
            server.restart = command == "restart"
            server.should_exit = True
        engine.control = control
        server.run(sockets=[sock])
    if getattr(server, "restart", False):
        if os.environ.get("IRODORI_BAT") == "1":
            sys.exit(75)
        import subprocess
        subprocess.Popen([sys.executable, "-B", "-s", "-u", "-X", "utf8", *sys.argv])


if __name__ == "__main__":
    main()
