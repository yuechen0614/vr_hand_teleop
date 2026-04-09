"""
VR Teleoperation System (Parallel Version + Smoothing + Debug)
============================================================
Fixed:
1. Worker output queue logic (prevents dropped new frames).
2. Added THUMB DEBUG logging.
3. Tuned Smoother.
"""

import time
import json
import os
import multiprocessing
import queue
from multiprocessing.shared_memory import SharedMemory
import numpy as np
import traceback
from typing import Dict, Optional

# Core Modules
from core.vr_tracking_process import VRTrackingProcess
from core.multiwork import hand_retargeting_worker
from utils.logging_config import get_logger

logger = get_logger("core.vr_teleop_parallel")
class VRTeleopSystemParallel:
    def __init__(self, config_path: str, vr_ip: Optional[str] = None, vr_port: Optional[int] = None):
        self.config_abs_path = os.path.abspath(config_path)
        if os.path.isdir(self.config_abs_path):
            candidates = [f for f in os.listdir(self.config_abs_path) if f.endswith('.json')]
            if candidates:
                self.config_abs_path = os.path.join(self.config_abs_path, candidates[0])
            else:
                raise FileNotFoundError(f"No JSON config found")
        self.config_dir = os.path.dirname(self.config_abs_path)
        
        with open(self.config_abs_path, 'r') as f:
            self.config = json.load(f)

        self.vr_ip, self.vr_port = self._resolve_vr_endpoint(vr_ip, vr_port)
        self.hand_names = sorted(self.config.get("hand_names", []))
        
        self.processes = []
        self._init_subsystems()
        
        self.queues = {}
        for side in self._get_enabled_sides():
            self.queues[f'{side}_in'] = multiprocessing.Queue(maxsize=1)
            self.queues[f'{side}_out'] = multiprocessing.Queue(maxsize=1)
        

        self._start_worker_processes()
        self.last_hand_results = {side: {} for side in self._get_enabled_sides()}

        # Shared Memory Setup
        self._init_shared_memory()

    def _init_shared_memory(self):
        """Initialize Shared Memory for low-latency IPC"""
        SHM_SIZE = 4096 
        SHM_NAME = 'vr_teleop_shm'
        
        try:
            self.shm = SharedMemory(name=SHM_NAME, create=True, size=SHM_SIZE)
        except FileExistsError:
            try:
                temp = SharedMemory(name=SHM_NAME)
                temp.close()
                temp.unlink()
            except:
                pass
            self.shm = SharedMemory(name=SHM_NAME, create=True, size=SHM_SIZE)
            
        # [0]: version (float), [1]: num_joints (float), [2:]: data
        self.shm_buffer = np.ndarray((512,), dtype=np.float64, buffer=self.shm.buf)
        self.shm_buffer[0] = 0.0 # Init version

    def _init_subsystems(self):
        logger.info("Initializing subsystems...")
        global_cfg = self.config.get("global", {})

        self.vr_tracking_proc = None
        self.vr_tracking_proc = VRTrackingProcess(host=self.vr_ip, port=self.vr_port, jsonl_path=None)
        self.side_configs = self._build_side_configs()

        self.hand_name = global_cfg.get("hand_name", "inspire").lower()

    def _resolve_vr_endpoint(self, vr_ip: Optional[str], vr_port: Optional[int]):
        network_cfg = self.config.get("network", {})
        vr_cfg = network_cfg.get("vr", {}) if isinstance(network_cfg, dict) else {}

        resolved_ip = vr_ip if vr_ip is not None else vr_cfg.get("ip", "127.0.0.1")
        resolved_port = vr_port if vr_port is not None else vr_cfg.get("port", 8765)

        return str(resolved_ip), int(resolved_port)

    def _start_worker_processes(self):
        repo_root = os.getcwd()

        for side in self._get_enabled_sides():
            cfg = self.side_configs.get(side, {})
            if cfg.get('enabled', False):
                hand_urdf = cfg.get("hand_urdf")
                if hand_urdf and not os.path.isabs(hand_urdf):
                    hand_urdf = os.path.join(repo_root, hand_urdf)
                
                retarget_yml_rel = cfg.get("retargeting_config")
                retarget_yml_abs = os.path.join(self.config_dir, retarget_yml_rel)

                if hand_urdf and os.path.exists(retarget_yml_abs):
                    p = multiprocessing.Process(
                        target=hand_retargeting_worker,
                        args=(
                            side.capitalize(),
                            self.hand_name,
                            hand_urdf,
                            retarget_yml_abs,
                            self.queues[f'{side}_in'],
                            self.queues[f'{side}_out']
                        ),
                        name=f"Worker-{side}"
                    )
                    p.daemon = True
                    p.start()
                    self.processes.append(p)

    def _get_last_vr_data(self):
        """Normalize wrist keys to left/right while preserving raw payload."""
        raw_json = self.vr_tracking_proc.call(timeout=0.01)
        if raw_json is None:
            return None
        left = raw_json.get("left", raw_json.get("l"))
        right = raw_json.get("right", raw_json.get("r"))

        # Optional swap correction based on x-position heuristic.
        try:
            if left is not None and right is not None:
                lx = left["wp"][0]
                rx = right["wp"][0]
                if rx < lx:
                    left, right = right, left
        except Exception:
            pass

        normalized = dict(raw_json)
        if left is not None:
            left["qpos"] = list(left["wp"]) + list(left["wq"])
            normalized["left"] = left
        if right is not None:
            right["qpos"] = list(right["wp"]) + list(right["wq"])
            normalized["right"] = right

        return normalized


    def _step(self) -> Dict[str, float]:
        
        final_targets = {}

        last_data = self._get_last_vr_data()

        if last_data is None:
            # print("No VR data received.")
            return {}
        

        for side in self._get_enabled_sides():
            if (not self.side_configs[side].get('enabled', False)) or (side not in last_data):
                print(f"Side {side} disabled or no data for this side in payload.")
                continue
            data_to_send = last_data[side]

            if self.side_configs[side].get('enabled') and side in last_data:
                q_in = self.queues[f'{side}_in']
                try:
                    if q_in.full(): q_in.get_nowait() 
                    q_in.put_nowait(data_to_send)
                except: 
                    pass

        for side in self._get_enabled_sides():
             if self.side_configs[side].get('enabled') and side in last_data:
                group_name = f"{side}_arm"
                final_targets[group_name] = last_data[side]["qpos"]

        new_hand_data = {}

        for side in self._get_enabled_sides():
            if self.side_configs[side].get('enabled'):
                q_out = self.queues[f'{side}_out']
                latest_res = None
                while True:
                    try:
                        latest_res = q_out.get_nowait()
                    except queue.Empty:
                        break
                if latest_res:
                    self.last_hand_results[side] = latest_res

                if self.last_hand_results[side]:
                    new_hand_data.update(self.last_hand_results[side])
        final_targets.update(new_hand_data)

        # # Output to Shared Memory - High Performance
        if final_targets:
            self._write_to_shm(final_targets)
        

        return final_targets

    def _write_to_shm(self, targets: Dict[str, float]):
        """
        A2: 写入 SHM 增加 seq + timestamp_ms + dt_ms
        Layout:
        [0] version (odd=writing, even=done)
        [1] count
        [2:2+count] values
        """
        values = []
        if "left_arm" in targets:
            values.extend(targets["left_arm"])
        if "right_arm" in targets:
            values.extend(targets["right_arm"])
        for name in self.hand_names:
            if name not in targets:
                time.sleep(0.0001)
                return
            values.append(targets[name])
        count = len(values)

        # 2) Version: mark writing
        current_ver = self.shm_buffer[0]
        self.shm_buffer[0] = current_ver + 1.0
        self.shm_buffer[1] = count

        # 3) Values write starts at index 2
        self.shm_buffer[2 : 2 + count] = values

        # 4) Version: mark done
        self.shm_buffer[0] = current_ver + 2.0

    def start(self):
        self.running = True
        # start tracking proc if configured
        if getattr(self, 'vr_tracking_proc', None):
            try:
                self.vr_tracking_proc.start()
            except Exception as e:
                logger.warning(f'Failed to start vr_tracking_proc: {e}')
        
        logger.info("🚀 Parallel VR Teleop Loop Started!")
        
        try:
            while self.running:

                self._step()  
                
        except KeyboardInterrupt:
            logger.info("Stopping...")
        except Exception as e:
            logger.error(f"Critical Error in Main Loop: {e}")
            traceback.print_exc()
        finally:
            self._shutdown()

    def _shutdown(self):
        logger.info("Shutting down processes...")
        for q_name in self.queues:
            if '_in' in q_name:
                try: self.queues[q_name].put("STOP")
                except: pass    
        for p in self.processes:
            if p.is_alive():
                p.terminate()
                p.join()

        # Cleanup Shared Memory
        try:
            if hasattr(self, 'shm'):
                self.shm.close()
                self.shm.unlink()
                logger.info("Shared Memory unlinked.")
        except Exception as e:
            logger.warning(f"Shared Memory cleanup failed: {e}")
    
    def _get_enabled_sides(self):
        return [s for s in ['left', 'right'] if self.side_configs.get(s, {}).get('enabled', False)]

    def _build_side_configs(self):
        cfg = {'left': {}, 'right': {}}
        bimanual = self.config.get('bimanual', {})
        for s in cfg: cfg[s].update(bimanual.get(s, {}))
        return cfg

if __name__ == "__main__":
    multiprocessing.freeze_support()
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/gr1t1_linkerhand/gr1t1_linkerhand.json")
    parser.add_argument("--vr-ip", default=None)
    parser.add_argument("--vr-port", type=int, default=None)
    args = parser.parse_args()
    VRTeleopSystemParallel(config_path=args.config, vr_ip=args.vr_ip, vr_port=args.vr_port).start()
