import multiprocessing
from typing import Any
import queue
import time
from copy import deepcopy
import traceback
from core.dex_retargeting_manager import DexRetargetingWrapper

# Worker 1 & 2: 手部重定向进程
def hand_retargeting_worker(
    side: str, 
    hand_name: str, 
    hand_urdf: str, 
    config_path: str, 
    input_q: multiprocessing.Queue, 
    output_q: multiprocessing.Queue
):
    try:
        print(f"🔥 [{side} Hand Worker] Initializing...")
        
        wrapper = DexRetargetingWrapper(
            hand_name=hand_name,
            side=side,
            hand_urdf_path=hand_urdf,
            config_path=config_path
        )
        
        print(f"✅ [{side} Hand Worker] Ready!")

        last_process_time = time.time()
        MIN_INTERVAL = 0.02
        
        while True:
            latest_data = None
            while True:
                try:
                    latest_data = input_q.get_nowait()
                    if latest_data == "STOP":
                        break
                except queue.Empty:
                    break
            
            if latest_data == "STOP":
                break

            if latest_data is None:
                time.sleep(0.001)
                continue

            now = time.time()
            if now - last_process_time < MIN_INTERVAL:
                continue
            last_process_time = now

            try:
                # print("worker running", time.time())
                result = wrapper.process_frame(latest_data)

                while not output_q.empty():
                    try:
                        output_q.get_nowait()
                    except queue.Empty:
                        break

                for _ in range(5):
                    try:
                        output_q.put(result, block=False)
                        break
                    except queue.Full:
                        try:
                            output_q.get_nowait()  # 丢弃旧结果
                        except queue.Empty:
                            pass
            except Exception as e:
                print(f"❌ [{side} Hand Worker] Critical Error: {e}")
                traceback.print_exc()
    except Exception as e:
        print(f"🔥 [{side} Hand Worker] Fatal Error: {e}")
        traceback.print_exc()