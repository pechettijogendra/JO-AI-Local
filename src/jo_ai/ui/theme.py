"""JO AI visual theme — macOS Notch-style Glossy Liquid Glass.

Black / white / grey monochrome with liquid glass translucency,
glossy sheen highlights, and smooth animated transitions.
"""

from __future__ import annotations

# ---------- Monochrome Palette ----------
BACKGROUND = "#000000"        # Pure black canvas behind glass
PANEL = "#0D0D0D"             # Glass base (slightly lighter than black)
RAISED = "#151515"            # Raised glass surfaces
CARD = "#0A0A0A"              # Message cards inside glass
BORDER = "#1A1A1A"            # Subtle glass borders
BORDER_BRIGHT = "#2A2A2A"     # Hover borders
BORDER_FOCUS = "#404040"      # Focus borders

# Glass glow / sheen
GLASS_GLOW = "#333333"        # Inner glossy highlight
GLASS_SHEEN = "#4A4A4A"       # Light reflection sheen
SHADOW = "#000000"            # Drop shadow

# Greyscale accents (no color)
ACCENT_PRIMARY = "#FFFFFF"    # Pure white
ACCENT_SECONDARY = "#888888"  # Mid grey
ACCENT_TERTIARY = "#555555"   # Darker grey
ACCENT_HOVER = "#2A2A2A"      # Hover state
ACCENT_ACTIVE = "#3A3A3A"     # Active state

# Status greys
STATUS_ONLINE = "#FFFFFF"
STATUS_THINKING = "#AAAAAA"
STATUS_ERROR = "#666666"
STATUS_LISTENING = "#FFFFFF"

# Text
TEXT_MAIN = "#FFFFFF"
TEXT_SECONDARY = "#888888"
TEXT_MUTED = "#555555"
TEXT_INVERSE = "#000000"

# ---------- Typography ----------
FONT_FAMILY = "Segoe UI, 'Microsoft YaHei', sans-serif"
FONT_SIZE_BASE = 13
FONT_SIZE_SMALL = 11
FONT_SIZE_LARGE = 16
FONT_SIZE_TITLE = 20

# ---------- Spacing ----------
PADDING_SM = 8
PADDING_MD = 16
PADDING_LG = 24
RADIUS_SM = 6
RADIUS_MD = 10
RADIUS_LG = 14
RADIUS_XL = 20
CAPSULE_HEIGHT = 56
CAPSULE_WIDTH = 320

# ---------- Animation ----------
ANIM_DURATION = 300   # ms
FADE_DURATION = 180   # ms
DOT_INTERVAL = 400    # ms
EXPAND_DURATION = 280 # ms
