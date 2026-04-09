"""Run a WebSocket bridge (tracking-style) in a separate process.

This process listens on a WebSocket (default 127.0.0.1:8765) and stores
the latest received JSON payload into a multiprocessing.Manager dict so
the parent process can fetch it via `call()`.

API mirrors `VRUSBProcess`: start(), stop(), call(timeout=None).

Optionally set `jsonl_path` to append each incoming frame to disk (JSONL),
making behavior equivalent to the existing `ws_bridge.py`.
"""
from multiprocessing import Process, Manager
import asyncio
import time
import json
from typing import Optional


def _process_main(shared, lock, host, port, jsonl_path):
    try:
        import websockets
    except Exception as e:
        print('[VRTrackingProcess] missing websockets:', e)
        shared['running'] = False
        return

    async def handler(websocket, path=None):
        addr = None
        try:
            addr = websocket.remote_address
        except Exception:
            pass
        print(f'[VRTrackingProcess] client connected: {addr}')
        async for msg in websocket:
            try:
                payload = json.loads(msg)
            except Exception:
                print('[VRTrackingProcess] received non-json, skipping')
                continue
            # ensure timestamp in ms
            payload.setdefault('t', int(time.time() * 1000))
            try:
                with lock:
                    shared['latest'] = payload
                    shared['last_id'] = shared.get('last_id', 0) + 1
            except Exception:
                pass
            if jsonl_path:
                try:
                    with open(jsonl_path, 'a', encoding='utf-8') as f:
                        f.write(json.dumps(payload, ensure_ascii=False) + '\n')
                except Exception as e:
                    print('[VRTrackingProcess] write error', e)

    async def server_main():
        print(f'[VRTrackingProcess] listening on {host}:{port}')
        async with websockets.serve(handler, host, port):
            # run until shared['running'] false
            while shared.get('running', True):
                await asyncio.sleep(0.1)

    # run asyncio loop
    shared['running'] = True
    shared['latest'] = None
    shared['last_id'] = 0
    try:
        asyncio.run(server_main())
    except Exception as e:
        print('[VRTrackingProcess] server error', e)
    shared['running'] = False


class VRTrackingProcess:
    def __init__(self, host: str = '127.0.0.1', port: int = 8765, jsonl_path: Optional[str] = None):
        self.host = host
        self.port = int(port)
        self.jsonl_path = jsonl_path
        self._manager = Manager()
        self._shared = self._manager.dict()
        self._lock = self._manager.Lock()
        self._proc: Optional[Process] = None

    def start(self):
        if self._proc and self._proc.is_alive():
            return
        self._proc = Process(target=_process_main, args=(self._shared, self._lock, self.host, self.port, self.jsonl_path), daemon=True)
        self._proc.start()

        # wait briefly for server to mark running
        t0 = time.time()
        timeout = 3.0
        while time.time() - t0 < timeout:
            if self._shared.get('running', False):
                return
            time.sleep(0.05)

    def stop(self, timeout: float = 2.0):
        try:
            self._shared['running'] = False
        except Exception:
            pass
        if self._proc:
            self._proc.join(timeout=timeout)
            if self._proc.is_alive():
                try:
                    self._proc.terminate()
                except Exception:
                    pass

    def call(self, timeout: Optional[float] = None):
        if timeout is None or timeout <= 0:
            with self._lock:
                return self._shared.get('latest')
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self._lock:
                v = self._shared.get('latest')
                if v is not None:
                    return v
            time.sleep(0.01)
        return None


if __name__ == '__main__':
    # simple demo when run directly
    p = VRTrackingProcess(jsonl_path=None)
    p.start()
    try:
        for _ in range(20):
            f = p.call(timeout=1.0)
            print('frame t=', f and f.get('t'))
            time.sleep(0.5)
    finally:
        p.stop()
