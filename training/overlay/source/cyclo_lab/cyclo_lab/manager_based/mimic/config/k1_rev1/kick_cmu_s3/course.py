"""Soccer section of the official course map, expressed relative to the ball (pure Python, no imports but math).

Source: ~/rl_project/official/kw_rl_termprj_2026/mission/src/k1_course/ course_cfg.py (CourseCfg defaults) and
terrain.py (CourseTerrainCfg.function, _goal).  The values are checked against the compiled MuJoCo course model by
~/rl_project/tools/kick_cmu_s3/mj_course_check.py.

Arena frame: origin = ball spawn on the ground, +x = to the right of the kick direction (course east),
+y = kick direction (course north, ball -> goal), z up.
"""

import math

# ------------------------------------------------------------------ course_cfg.py values
L = 28.0 / 3  # :52
TRACK_WIDTH = 0.90 + 0.292  # :54
WALL_THICKNESS = 0.10  # :56
WALL_HEIGHT = 1.5  # :57
SOCCER_WIDTH_SCALE = 2.3  # :88
FIN_X_LAST = 3.9 * (L / 12.0)  # :91 fin_x[-1] scaled by sx(); a south fin (sides alternate, first north)
FIN_THICKNESS = 0.10  # :95
BALL_RADIUS = 0.11  # :96
BALL_X = 1.2  # :98
GOAL_WIDTH = 0.60  # :103
GOAL_HEIGHT = 0.40  # :104
GOAL_DEPTH = 0.60  # :105
POST_RADIUS = 0.03  # :106
HALF_W = TRACK_WIDTH / 2
SOCCER_EXTRA = (SOCCER_WIDTH_SCALE - 1.0) * TRACK_WIDTH
TOP_Y0 = L - HALF_W  # south face of the soccer corridor (central block)
TOP_Y1 = L + HALF_W + SOCCER_EXTRA  # north face (goal wall)
BALL_Y = (TOP_Y0 + TOP_Y1) / 2  # ball_pos
# physics (compiled model): wall geoms friction 1.0 (MuJoCo default), ball 0.8, equal priority -> 1.0
WALL_FRICTION = 1.0
# rebound speed ratio of the ball off the course walls / posts measured in MuJoCo (0.08-0.17 at 1.5-5.5 m/s)
WALL_RESTITUTION = 0.12

# ------------------------------------------------------------------ distances from the ball spawn [m]
NORTH = TOP_Y1 - BALL_Y  # 1.371: goal wall face (= goal line)
SOUTH = BALL_Y - TOP_Y0  # 1.371: central block face
WEST = BALL_X + HALF_W  # 1.796: west outer wall face
EAST = (FIN_X_LAST - FIN_THICKNESS / 2) - BALL_X  # 1.783: last fin, face towards the ball

SCORE_LINE_Y = NORTH + BALL_RADIUS  # 1.481: course_cfg.py ball_scored
SCORE_HALF_WIDTH = GOAL_WIDTH / 2  # 0.30
GOAL_GAP = GOAL_WIDTH / 2 + 2 * POST_RADIUS  # 0.36: half width of the opening in the north wall
POST_X = GOAL_WIDTH / 2 + POST_RADIUS  # 0.33
GOAL_LINE_CENTRE_Y = NORTH + WALL_THICKNESS / 2  # 1.421: posts and crossbar axis
CROSSBAR_Z = GOAL_HEIGHT + POST_RADIUS  # 0.43
FRAME_TOP = GOAL_HEIGHT + 2 * POST_RADIUS  # 0.46

# playing area the robot must stay in (x_min, x_max, y_min, y_max)
RECTANGLE = (-WEST, EAST, -SOUTH, NORTH)

# central block face: its west end is at course x = HALF_W (west of that is the open hurdle corridor)
BLOCK_WEST_X = HALF_W - BALL_X  # -0.604
FIN_NORTH_Y = (TOP_Y0 + SOCCER_EXTRA) - BALL_Y  # 0.179: north end of the last (south) fin
# walls are cut at the playing area (+ wall thickness); the course continues beyond
_X_MIN, _X_MAX = -WEST - WALL_THICKNESS, EAST + WALL_THICKNESS
_Y_MIN = -SOUTH - WALL_THICKNESS


def _box(name, x0, x1, y0, y1, z0, z1):
    """(name, centre, size) of an axis-aligned box."""
    return (name, ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), (x1 - x0, y1 - y0, z1 - z0))


def wall_boxes():
    """Walls, central block, last fin, wall above the goal mouth and the net box."""
    t, h = WALL_THICKNESS, WALL_HEIGHT
    back = NORTH + GOAL_DEPTH  # terrain.py: yb = Y1 + depth
    nt = 0.02
    boxes = [
        _box("north_left", _X_MIN, -GOAL_GAP, NORTH, NORTH + t, 0.0, h),
        _box("north_right", GOAL_GAP, _X_MAX, NORTH, NORTH + t, 0.0, h),
        _box("above_goal", -GOAL_GAP, GOAL_GAP, NORTH, NORTH + t, FRAME_TOP, h),
        _box("central_block", BLOCK_WEST_X, _X_MAX, _Y_MIN, -SOUTH, 0.0, h),
        _box("west_wall", _X_MIN, -WEST, _Y_MIN, NORTH + t, 0.0, h),
        _box("last_fin", EAST, EAST + FIN_THICKNESS, -SOUTH, FIN_NORTH_Y, 0.0, h),
        _box("net_left", -GOAL_GAP - nt, -GOAL_GAP, NORTH + t, back, 0.0, FRAME_TOP),
        _box("net_right", GOAL_GAP, GOAL_GAP + nt, NORTH + t, back, 0.0, FRAME_TOP),
        _box("net_back", -GOAL_GAP - nt, GOAL_GAP + nt, back, back + nt, 0.0, FRAME_TOP),
        _box("net_roof", -GOAL_GAP - nt, GOAL_GAP + nt, NORTH + t, back + nt, FRAME_TOP, FRAME_TOP + nt),
    ]
    return boxes


def frame_capsules():
    """Posts and crossbar: (name, centre, radius, cylinder length, axis)."""
    half = GOAL_HEIGHT / 2 + POST_RADIUS / 2  # terrain.py _goal
    return [
        ("post_left", (-POST_X, GOAL_LINE_CENTRE_Y, half), POST_RADIUS, 2 * half, "Z"),
        ("post_right", (POST_X, GOAL_LINE_CENTRE_Y, half), POST_RADIUS, 2 * half, "Z"),
        ("crossbar", (0.0, GOAL_LINE_CENTRE_Y, CROSSBAR_Z), POST_RADIUS, 2 * (GOAL_WIDTH / 2 + POST_RADIUS), "X"),
    ]


def arena_yaw(kick_direction) -> float:
    """Yaw [rad] of the arena frame in the training frame: arena +y = kick direction."""
    return math.atan2(kick_direction[1], kick_direction[0]) - math.pi / 2
