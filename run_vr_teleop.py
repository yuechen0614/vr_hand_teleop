#!/usr/bin/env python3
"""
VR Teleoperation Runner Script
===============================
This script starts the VR teleoperation system.

Usage:
    python run_vr_teleop.py --config config/standard.json
    python run_vr_teleop.py --config config --vr-port 8765
"""

import argparse
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.vr_teleop_system import VRTeleopSystemParallel


def main():
    parser = argparse.ArgumentParser(
        description="VR Teleoperation System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Run with default config directory
    python run_vr_teleop.py --config config
    
    # Run with specific config file
    python run_vr_teleop.py --config config/h1_config.json
    
    # Run without GUI (headless)
    python run_vr_teleop.py --config config --no-gui
    
    # Use custom VR WebSocket port
    python run_vr_teleop.py --config config --vr-port 9000
"""
    )
    
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="config",
        help="Path to configuration JSON file or directory (default: config)"
    )
    
    parser.add_argument(
        "--vr-ip",
        type=str,
        default="127.0.0.1",
        help="IP address for VR data input (default: 127.0.0.1)"
    )
    
    parser.add_argument(
        "--vr-port",
        type=int,
        default=8765,
        help="WebSocket port for VR data input (default: 8765)"
    )

    args = parser.parse_args()
    
    # Validate config path
    if not os.path.exists(args.config):
        print(f"Error: Config path not found: {args.config}")
        sys.exit(1)
        
    print("=" * 60)
    print("VR Teleoperation System")
    print("=" * 60)
    print(f"Config: {args.config}")
    print(f"VR IP: {args.vr_ip}")
    print(f"VR WebSocket Port: {args.vr_port}")
    print("=" * 60)
    print()
    print("Connect your VR device to ws://[your-ip]:{} ".format(args.vr_port))
    print("Press Ctrl+C to stop")
    print()
    
    try:
        system = VRTeleopSystemParallel(
            config_path=args.config,
            vr_ip=args.vr_ip,
            vr_port=args.vr_port,
        )
        system.start()
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
