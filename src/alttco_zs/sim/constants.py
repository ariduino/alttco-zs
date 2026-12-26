"""Exact ALTTCO physics constants, special tile IDs, actions, and obs dimensions.

Verified read-only from ALTTCO/scripts/player.gd and special tile scenes.
"""

from __future__ import annotations

# Simulation timing
PHYSICS_HZ = 60
FIXED_DT = 1.0 / PHYSICS_HZ
FRAME_SKIP = 2  # Locked v1 decision rate: 30 Hz
DECISION_HZ = PHYSICS_HZ // FRAME_SKIP

# Geometry
TILE_SIZE = 8
PLAYER_HALF_W = 2.0  # CapsuleShape2D(radius=2.0, height=12.0) -> 4 x 12 px
PLAYER_HALF_H = 6.0

# Player physics (player.gd)
MOVE_SPEED = 120.0
JUMP_POWER = -300.0
GRAVITY = 1000.0
TERMINAL_VEL = 500.0
JUMP_RELEASE_FACTOR = 0.1
FREEZE_SLIDE_SPEED = 100.0
SPRING_POWER = -400.0

# Player timers (seconds)
UNFROZEN_TIME = 15.0
FROZEN_TIME = 5.0
COYOTE_TIME = 0.1
JUMP_BUFFER_TIME = 0.1

# Special tile timers (60 Hz frames)
WATER_FREEZE_FRAMES = 240       # 4.0 s solid ice
CLOUD_ANIM_FRAMES = 120         # 2.0 s total animation
CLOUD_PASSABLE_THRESHOLD = 30   # passable while poof_frames > 30 (first 1.5 s = 90 frames)
SPRING_CD_FRAMES = 60           # 1.0 s cooldown

# Special tile trigger areas (relative to tile center)
WATER_AREA_HALF = 10.0          # 20 x 20 Area2D
CLOUD_AREA_HALF = 10.0          # 20 x 20 Area2D
SPRING_AREA_HALF = 4.0          # 8 x 8 Area2D
FREEZER_RADIUS = 3.75           # CircleShape2D r=3.75
FIREPLACE_HALF_W = 24.0         # 48 x 48 Area2D
FIREPLACE_HALF_H = 24.0
FIREPLACE_OFFSET_Y = -19.0      # offset (0, -19) relative to tile center

# Special tile scene IDs in ALTTCO/scenes/level.tscn
TILE_EMPTY = 0
TILE_WATER = 2
TILE_FIREPLACE = 3
TILE_FREEZER = 4
TILE_CLOUD = 5
TILE_SPRING = 6

SPECIAL_TILE_NAMES: dict[int, str] = {
    TILE_WATER: "water_block",
    TILE_FIREPLACE: "fireplace",
    TILE_FREEZER: "freezer_block",
    TILE_CLOUD: "cloud_block",
    TILE_SPRING: "spring",
}

# Action space: 3 binary buttons -> 8 raw combinations (SOCD allowed)
BIT_LEFT = 1
BIT_RIGHT = 2
BIT_JUMP = 4
NUM_ACTIONS = 8

# Pure sight-reading observation dimensions (NO global x/y, NO BFS)
OBS_WINDOW = 33
OBS_HALF = 16
OBS_CHANNELS = 9
PROP_DIM = 18
