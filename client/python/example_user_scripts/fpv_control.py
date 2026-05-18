"""
FPV drone control: keyboard (WASD + arrows) + mouse (yaw).
Uses OpenCV window for camera display and input — no root required.

Controls:
  W/S          : forward / back
  A/D          : strafe left / right
  Up/Down      : altitude up / down
  Mouse X      : yaw (look left / right)
  L            : land
  Q / Esc      : quit
"""

import asyncio
import cv2
import numpy as np

from projectairsim import ProjectAirSimClient, Drone, World
from projectairsim.utils import projectairsim_log

# --- Shared state updated by OpenCV mouse callback ---
_mouse_dx = 0
_last_mouse_x = None


def _mouse_callback(event, x, y, flags, param):
    global _mouse_dx, _last_mouse_x
    if event == cv2.EVENT_MOUSEMOVE:
        if _last_mouse_x is not None:
            _mouse_dx += x - _last_mouse_x
        _last_mouse_x = x
    # TODO: Handle mouse leave
    # elif event == cv2.LEAVE:
    #     _last_mouse_x = None


async def main():
    global _mouse_dx

    client = ProjectAirSimClient()
    cur_frame = None
    collision_info = None

    try:
        client.connect()
        world = World(client, "scene_fpv_drone.jsonc", delay_after_load_sec=2)
        drone = Drone(client, world, "Drone1")

        # FPV camera: nose-mounted, 20° downward tilt, moves with the drone
        def on_frame(_, msg):
            nonlocal cur_frame
            cur_frame = msg

        def on_collision(_, msg):
            nonlocal collision_info
            collision_info = msg
            projectairsim_log().warning(f"COLLISION: {msg}")

        client.subscribe(drone.sensors["FPV"]["scene_camera"], on_frame)
        client.subscribe(drone.robot_info["collision_info"], on_collision)

        # OpenCV window — captures keyboard and mouse without root
        WIN = "FPV | WASD move | Up/Down alt | Mouse yaw | L land | Q quit"
        cv2.namedWindow(WIN)
        cv2.setMouseCallback(WIN, _mouse_callback)

        drone.enable_api_control()
        drone.arm()

        projectairsim_log().info("Takeoff...")
        await (await drone.takeoff_async())
        projectairsim_log().info("Airborne — controls active")

        SPEED = 5.0        # m/s translational
        YAW_SPEED = 60.0   # deg/s max yaw
        MOUSE_SENS = 0.3   # deg/s per pixel of mouse movement
        DT = 0.05          # control loop period (20 Hz)
        LOOP_MS = int(DT * 1000)

        # OpenCV arrow key codes on Linux (waitKeyEx)
        KEY_UP    = 65362
        KEY_DOWN  = 65364

        running = True
        while running:
            # Display latest camera frame
            if cur_frame is not None:
                arr = np.frombuffer(cur_frame["data"], dtype=np.uint8).copy()
                img = arr.reshape([cur_frame["height"], cur_frame["width"], 3])
                if collision_info is not None:
                    cv2.putText(img, "COLLISION", (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                                1.5, (0, 0, 255), 3)
                cv2.imshow(WIN, img)

            key = cv2.waitKeyEx(LOOP_MS)

            # --- Keyboard → velocity components (body frame) ---
            vx, vy, vz = 0.0, 0.0, 0.0

            if   key == ord('w'): vx =  SPEED
            elif key == ord('s'): vx = -SPEED

            if   key == ord('a'): vy = -SPEED
            elif key == ord('d'): vy =  SPEED

            if   key == KEY_UP:   vz = -SPEED   # NED: negative Z = up
            elif key == KEY_DOWN: vz =  SPEED

            if key == ord('l'):
                projectairsim_log().info("Landing...")
                await (await drone.land_async())
                running = False

            if key in (ord('q'), 27):  # Q or Esc
                running = False

            # --- Mouse → yaw rate ---
            dx, _mouse_dx = _mouse_dx, 0          # consume accumulated delta
            yaw_rate = dx * MOUSE_SENS / DT        # scale to deg/s
            yaw_rate = max(-YAW_SPEED, min(YAW_SPEED, yaw_rate))

            # --- Send commands ---
            if vx or vy or vz:
                await drone.move_by_velocity_body_frame_async(vx, vy, vz, DT)
            if abs(yaw_rate) > 1.0:
                await drone.rotate_by_yaw_rate_async(yaw_rate, DT)

            await asyncio.sleep(0.001)

        drone.disarm()
        drone.disable_api_control()

    except Exception as e:
        projectairsim_log().error(f"Error: {e}", exc_info=True)

    finally:
        client.disconnect()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    asyncio.run(main())
