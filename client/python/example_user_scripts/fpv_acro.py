"""
FPV acro-mode (angle-rate) drone control.

Sends RC channels directly to SimpleFlight — bypasses the high-level Drone API
and its velocity stabilizer. Sticks command rotation *rates*, not velocities.
The drone holds its attitude when sticks are released, just like a real FPV drone.

Controls:
  W / S       : pitch forward / backward
  A / D       : roll left / right
  Up / Down   : throttle up / down  (accumulates — like a real throttle stick)
  Mouse X     : yaw
  T           : arm   (throttle must be at zero, holds gesture 250ms)
  Y           : disarm
  Q / Esc     : quit
"""

import time
import cv2
import numpy as np

import projectairsim
import projectairsim.rc
from projectairsim import ProjectAirSimClient, Drone, World
from projectairsim.utils import projectairsim_log

# SimpleFlight RC channel indices (from rc.py)
CH_ROLL     = 0   # [-1.0, 1.0]   right = +1
CH_YAW      = 1   # [-1.0, 1.0]   right = +1
CH_THROTTLE = 2   # [ 0.0, 1.0]
CH_PITCH    = 3   # [-1.0, 1.0]   forward = -1 (SimpleFlight convention)
CH_ACRO     = 4   # 0 = angle-level (self-leveling),  1 = angle-rate (acro)
CH_API      = 5   # 0 = RC control,  1 = Python API override

_mouse_dx = 0
_last_mouse_x = None


def _mouse_callback(event, x, y, flags, param):
    global _mouse_dx, _last_mouse_x
    if event == cv2.EVENT_MOUSEMOVE:
        if _last_mouse_x is not None:
            _mouse_dx += x - _last_mouse_x
        _last_mouse_x = x
    #TODO: Handle mouse leave
    # elif event == cv2.EVENT_MOUSELEAVE:
    #     _last_mouse_x = None


def _send_arm(rc, throttle_hold=0.0):
    """Send the SimpleFlight arm gesture for 250ms."""
    with rc._lock:
        rc._channels = [-1.0, 1.0, throttle_hold, 1.0, 1.0, 0.0]
    time.sleep(0.25)


def _send_disarm(rc):
    """Send the SimpleFlight disarm gesture for 250ms."""
    with rc._lock:
        rc._channels = [1.0, -1.0, 0.0, 1.0, 1.0, 0.0]
    time.sleep(0.25)


def main():
    global _mouse_dx

    client = ProjectAirSimClient()
    cur_frame = None
    collision = False
    rc = None

    try:
        client.connect()
        world = World(client, "scene_acro_drone.jsonc", delay_after_load_sec=2)

        # Drone object used only for sensor and collision topic subscriptions.
        # We do NOT call enable_api_control() or arm() — RC mode owns the drone.
        drone = Drone(client, world, "Drone1")

        def on_frame(_, msg):
            nonlocal cur_frame
            cur_frame = msg

        def on_collision(_, msg):
            nonlocal collision
            collision = True
            projectairsim_log().warning(f"COLLISION: {msg}")

        client.subscribe(drone.sensors["FPV"]["scene_camera"], on_frame)
        client.subscribe(drone.robot_info["collision_info"], on_collision)

        # RC controller starts a background sender thread that periodically
        # republishes whatever is in rc._channels to SimpleFlight.
        rc = projectairsim.rc.SimpleFlightRC(client, "Drone1")

        throttle = 0.0
        with rc._lock:
            rc._channels = [0.0, 0.0, throttle, 0.0, 1.0, 0.0]  # acro, RC control

        WIN = "ACRO FPV  |  WASD pitch/roll  |  Up/Down throttle  |  Mouse yaw  |  T arm  |  Y disarm  |  Q quit"
        cv2.namedWindow(WIN)
        cv2.setMouseCallback(WIN, _mouse_callback)

        MOUSE_SENS    = 0.015   # yaw deflection per pixel of mouse movement
        THROTTLE_STEP = 0.02    # throttle change per frame while key is held
        DT_MS         = 33      # ~30 Hz loop

        KEY_UP   = 65362
        KEY_DOWN = 65364

        projectairsim_log().info("T to arm (throttle at zero), then Up arrow to lift.")

        running = True
        while running:
            if cur_frame is not None:
                arr = np.frombuffer(cur_frame["data"], dtype=np.uint8).copy()
                img = arr.reshape([cur_frame["height"], cur_frame["width"], 3])
                h, w = img.shape[:2]

                # Throttle bar on the left
                bar_h   = h // 2
                bar_top = h // 4
                bar_x   = 20
                bar_w   = 10
                fill    = int(bar_h * throttle)
                cv2.rectangle(img, (bar_x, bar_top), (bar_x + bar_w, bar_top + bar_h), (180, 180, 180), 1)
                cv2.rectangle(img, (bar_x, bar_top + bar_h - fill), (bar_x + bar_w, bar_top + bar_h), (0, 255, 80), -1)
                cv2.putText(img, f"{int(throttle * 100):3d}%", (bar_x - 4, bar_top + bar_h + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 80), 1)

                cv2.putText(img, "ACRO", (w - 75, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

                if collision:
                    cv2.putText(img, "COLLISION", (w // 2 - 110, h // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

                cv2.imshow(WIN, img)

            key = cv2.waitKeyEx(DT_MS)

            # --- Sticks ---
            roll, pitch = 0.0, 0.0

            if   key == ord('w'): pitch = -1.0   # forward (SimpleFlight: negative = nose down)
            elif key == ord('s'): pitch =  1.0

            if   key == ord('a'): roll = -1.0
            elif key == ord('d'): roll =  1.0

            if   key == KEY_UP:   throttle = min(1.0, throttle + THROTTLE_STEP)
            elif key == KEY_DOWN: throttle = max(0.0, throttle - THROTTLE_STEP)

            # --- Arm / disarm (blocks 250ms, fine since it's a one-shot gesture) ---
            if key == ord('t'):
                _send_arm(rc)
                throttle = 0.0

            if key == ord('y'):
                _send_disarm(rc)
                throttle = 0.0

            if key in (ord('q'), 27):
                running = False

            # --- Mouse → yaw ---
            dx, _mouse_dx = _mouse_dx, 0
            yaw = max(-1.0, min(1.0, dx * MOUSE_SENS))

            # --- Publish RC channels ---
            with rc._lock:
                rc._channels = [roll, yaw, throttle, pitch, 1.0, 0.0]

    except Exception as e:
        projectairsim_log().error(f"Error: {e}", exc_info=True)

    finally:
        if rc is not None:
            rc.stop()
        client.disconnect()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
