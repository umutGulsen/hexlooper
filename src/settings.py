import json
from pathlib import Path

config = json.loads(Path(__file__).with_name("config.json").read_text())
colors = {
    "BLACK": (45, 45, 45),
    "WHITE": (255, 255, 255),
    "GRAY": (200, 200, 200),
    "GREEN": (0, 153, 51),
    "PLAYER_COLOR": (153, 0, 0),
    "HIGHLIGHT_COLOR": (255, 255, 0),  # Yellow for highlight
    "TRACK_COLOR": (102, 153, 255)
}
