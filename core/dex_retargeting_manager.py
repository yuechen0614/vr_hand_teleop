"""
DexRetargeting Manager (Manual Scaling Version)
===============================================
"""
import logging
import numpy as np
from typing import Dict, Any, Optional
from pathlib import Path
from copy import deepcopy
import sys
import os
import yaml

# 路径设置
dex_retargeting_path = os.path.join(os.getcwd(), "third_party", "vr-dex-retargeting", "src")
sys.path.append(dex_retargeting_path)

from dex_retargeting.retargeting_config import RetargetingConfig

from wuji_retargeting import Retargeter

logger = logging.getLogger("core.dex_retargeting")

OPERATOR2MANO_RIGHT = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
OPERATOR2MANO_LEFT = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]])

class DexRetargetingWrapper:
    def __init__(self, hand_name: str, side: str, hand_urdf_path: str = None, config_path: str = None):
        self.side = side.capitalize()
        self.hand_name = hand_name.lower()
        self.manual_scales = {
            "thumb": 1.1,  
            "index": 1.1,  
            "middle": 1.1,  
            "ring": 1.1,   
            "pinky": 1.1
        }
        if self.hand_name == "linkerhand":
            # LinkerHand 需要更大的缩放，尤其是小指
            self.manual_scales = {
                "thumb": 1.4,  
                "index": 1.4,  
                "middle": 1.4,  
                "ring": 1.4,   
                "pinky": 1.4   
            }
        logger.info(f"[{self.side}] Using manual scaling factors: {self.manual_scales}")

        # 1. Load Config
        self.config_path = config_path
        logger.info(f"[{self.side}] Loading config: {config_path}")
        
        # 2. Init Retargeting
        override_dict = {}
        if hand_urdf_path:
            override_dict['urdf_path'] = str(hand_urdf_path)
            
        try:
            if self.hand_name == "wujihand":
                self.retargeting = Retargeter.from_yaml(config_path, hand_side=self.side.lower())
                self.joint_names = [ 
                                'left_finger1_joint1', 'left_finger1_joint2', 'left_finger1_joint3', 'left_finger1_joint4',
                                'left_finger2_joint1', 'left_finger2_joint2', 'left_finger2_joint3', 'left_finger2_joint4',
                                'left_finger3_joint1', 'left_finger3_joint2', 'left_finger3_joint3', 'left_finger3_joint4',
                                'left_finger4_joint1', 'left_finger4_joint2', 'left_finger4_joint3', 'left_finger4_joint4',
                                'left_finger5_joint1', 'left_finger5_joint2', 'left_finger5_joint3', 'left_finger5_joint4'
                                ] if self.side == "Left" else [
                                'right_finger1_joint1', 'right_finger1_joint2', 'right_finger1_joint3', 'right_finger1_joint4',
                                'right_finger2_joint1', 'right_finger2_joint2', 'right_finger2_joint3', 'right_finger2_joint4',
                                'right_finger3_joint1', 'right_finger3_joint2', 'right_finger3_joint3', 'right_finger3_joint4',
                                'right_finger4_joint1', 'right_finger4_joint2', 'right_finger4_joint3', 'right_finger4_joint4',
                                'right_finger5_joint1', 'right_finger5_joint2', 'right_finger5_joint3', 'right_finger5_joint4'
                                ]
                logger.info(f"[{self.side}] Init Success. Joints: {len(self.joint_names)}")
                self.operator2mano = OPERATOR2MANO_RIGHT if self.side == "Right" else OPERATOR2MANO_LEFT
            else:
                retargeting_config = self._load_dex_retargeting_config(config_path, override_dict)
                self.retargeting = retargeting_config.build()
                self.joint_names = self.retargeting.joint_names
                self.operator2mano = OPERATOR2MANO_RIGHT if self.side == "Right" else OPERATOR2MANO_LEFT
                logger.info(f"[{self.side}] Init Success. Joints: {len(self.joint_names)}")
        except Exception as e:
            logger.error(f"[{self.side}] Init Failed: {e}")
            raise e

    def _load_dex_retargeting_config(self, config_path: str, override_dict: Dict[str, Any]) -> RetargetingConfig:
        config_path = Path(config_path).resolve()
        with config_path.open("r") as f:
            yaml_config = yaml.load(f, Loader=yaml.FullLoader)

        cfg = self._extract_side_retargeting_config(yaml_config)
        RetargetingConfig.set_default_urdf_dir(config_path.parent)
        return RetargetingConfig.from_dict(deepcopy(cfg), override=override_dict)

    def _extract_side_retargeting_config(self, yaml_config: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(yaml_config, dict):
            raise ValueError(f"[{self.side}] Invalid retargeting config format: expected mapping")

        side_key = self.side.lower()
        retargeting_block = yaml_config.get("retargeting")
        if not isinstance(retargeting_block, dict):
            raise ValueError(
                f"[{self.side}] Unified retargeting config must define a top-level 'retargeting' mapping."
            )

        defaults_cfg = retargeting_block.get("defaults", {})
        if defaults_cfg is None:
            defaults_cfg = {}
        if not isinstance(defaults_cfg, dict):
            raise ValueError(f"[{self.side}] 'retargeting.defaults' must be a mapping if provided.")

        side_cfg = retargeting_block.get(side_key)
        if not isinstance(side_cfg, dict):
            available_sides = [key for key in ("left", "right") if isinstance(retargeting_block.get(key), dict)]
            raise ValueError(
                f"[{self.side}] Missing 'retargeting.{side_key}' in unified retargeting config. "
                f"Available sides: {available_sides or 'none'}."
            )

        merged_cfg = deepcopy(defaults_cfg)
        merged_cfg.update(side_cfg)
        return merged_cfg

    def process_frame(self, hand_json_data: Dict[str, Any]) -> Dict[str, float]:
        if not hand_json_data: return {}

        landmarks = self._convert_vr_to_mediapipe(hand_json_data)
        if landmarks is None or landmarks.shape != (21, 3): return {}
        
        joint_pos = landmarks.copy()
        
        wrist_pos = joint_pos[0:1, :].copy()
        joint_pos = joint_pos - wrist_pos
        
        wrist_rot = self._estimate_frame_from_hand_points(joint_pos)
        joint_pos = joint_pos @ wrist_rot @ self.operator2mano

        if self.hand_name == "xhand":
            joint_pos = self.adaptive_retargeting_xhand(joint_pos)

        joint_pos[1:5] *= self.manual_scales.get("thumb", 1.0)
        joint_pos[5:9] *= self.manual_scales.get("index", 1.0)
        joint_pos[9:13] *= self.manual_scales.get("middle", 1.0)
        joint_pos[13:17] *= self.manual_scales.get("ring", 1.0)
        joint_pos[17:21] *= self.manual_scales.get("pinky", 1.0)

        if self.hand_name == "wujihand":
            qpos = self.retargeting.optimizer.solve(joint_pos)
            
            if hasattr(self.retargeting, 'lp_filter'):
                qpos = self.retargeting.lp_filter.next(qpos)
                
        else:
            retargeting_type = self.retargeting.optimizer.retargeting_type
            indices = self.retargeting.optimizer.target_link_human_indices

            if retargeting_type == "POSITION":
                ref_value = joint_pos[indices, :]
            else:
                origin_indices = indices[0, :]
                task_indices = indices[1, :]
                ref_value = joint_pos[task_indices, :] - joint_pos[origin_indices, :]

            qpos = self.retargeting.retarget(ref_value)
        
        result = {}
        for i, name in enumerate(self.joint_names):
            if i < len(qpos):
                result[name] = float(qpos[i])
        return result

    def _convert_vr_to_mediapipe(self, vr_hand_data):
        landmarks = np.zeros((21, 3), dtype=np.float32)
        wp = vr_hand_data["wp"]
        j = vr_hand_data["j"]
        landmarks[0, :] = wp[:3]
        for i in range(20):
            base = i * 3
            landmarks[i + 1, 0] = j[base + 0]
            landmarks[i + 1, 1] = j[base + 1]
            landmarks[i + 1, 2] = j[base + 2]
        
        return landmarks

    def _estimate_frame_from_hand_points(self, keypoint_3d_array: np.ndarray) -> np.ndarray:
        assert keypoint_3d_array.shape == (21, 3)
        
        points = keypoint_3d_array[[0, 5, 9], :]
        x_vector = points[0] - points[2]
        points = points - np.mean(points, axis=0, keepdims=True)
        
        _, _, v = np.linalg.svd(points)
        normal = v[2, :] 

        x = x_vector - np.sum(x_vector * normal) * normal
        x = x / np.linalg.norm(x)  # 归一化为单位向量
        z = np.cross(x, normal)

        if np.sum(z * (points[1] - points[2])) < 0:
            normal *= -1
            z *= -1
        
        frame = np.stack([x, normal, z], axis=1)
        return frame
    
    def adaptive_retargeting_xhand(self, landmarks):
        """
        Apply adaptive pinky retargeting specifically for XHand robot.
        Compensates for human-to-robot finger length differences by using
        adaptive scaling based on finger extension state.
        
        Args:
            landmarks: np.ndarray of shape (21, 3) with hand landmarks
            
        Returns:
            np.ndarray of shape (21, 3) with retargeted landmarks
        """
        landmarks = landmarks.copy()
        
        pinky_mcp = 17   # PINKY_MCP (base)
        pinky_pip = 18   # PINKY_PIP
        pinky_dip = 19   # PINKY_DIP  
        pinky_tip = 20   # PINKY_TIP
        
        # Adaptive scaling based on finger curl state
        # Calculate finger extension (distance from MCP to TIP)
        pinky_extension = np.linalg.norm(landmarks[pinky_tip] - landmarks[pinky_mcp])
        
        # Scale more when extended (for reaching), less when curled (for fist-making)
        # Tuned specifically for XHand robot kinematics
        max_extension = 0.10
        min_extension = 0.03
        
        # Normalize extension ratio (0.0 = fully curled, 1.0 = fully extended)
        extension_ratio = np.clip((pinky_extension - min_extension) / (max_extension - min_extension), 0.0, 1.0)
        
        # Adaptive scaling: more scaling when extended, less when curled
        base_scale = 1.2   # Minimum scaling for curled positions
        max_scale = 2.2    # Maximum scaling for extended positions
        
        adaptive_scale = base_scale + (max_scale - base_scale) * extension_ratio
        
        # Apply same adaptive scaling to all segments
        mcp_to_pip_scale = adaptive_scale
        pip_to_dip_scale = adaptive_scale  
        dip_to_tip_scale = adaptive_scale
        
        # Apply progressive scaling along kinematic chain
        # Start from MCP (base remains unchanged) and extend each segment
        
        # Extend MCP->PIP segment
        mcp_to_pip_vector = landmarks[pinky_pip] - landmarks[pinky_mcp]
        landmarks[pinky_pip] = landmarks[pinky_mcp] + mcp_to_pip_vector * mcp_to_pip_scale
        
        # Extend PIP->DIP segment (using new PIP position)
        pip_to_dip_vector = landmarks[pinky_dip] - landmarks[pinky_pip]  
        landmarks[pinky_dip] = landmarks[pinky_pip] + pip_to_dip_vector * pip_to_dip_scale
        
        # Extend DIP->TIP segment (using new DIP position)
        dip_to_tip_vector = landmarks[pinky_tip] - landmarks[pinky_dip]
        landmarks[pinky_tip] = landmarks[pinky_dip] + dip_to_tip_vector * dip_to_tip_scale
        
        return landmarks
 
