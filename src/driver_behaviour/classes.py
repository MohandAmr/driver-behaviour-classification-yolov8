"""The 10 driver behaviour classes the model predicts."""

CLASSES = [
    "safe_driving",
    "texting",
    "phone_call",
    "drinking",
    "operating_radio",
    "reaching_behind",
    "hair_and_makeup",
    "talking_to_passenger",
    "drowsy",
    "checking_mirror",
]

# Short descriptions, used in the README and in reports.
DESCRIPTIONS = {
    "safe_driving": "Both hands on the wheel, eyes on the road",
    "texting": "Typing on a phone with either hand",
    "phone_call": "Holding a phone to the ear",
    "drinking": "Drinking from a cup or bottle",
    "operating_radio": "Reaching for the radio / dashboard controls",
    "reaching_behind": "Turning round to reach into the back seat",
    "hair_and_makeup": "Fixing hair or applying make-up",
    "talking_to_passenger": "Head turned towards the passenger",
    "drowsy": "Eyes closed, yawning or head nodding",
    "checking_mirror": "Short glance at a side or rear-view mirror",
}

# Behaviours that should raise an alert in a real-time system.
# checking_mirror is a normal, safe action and must not be flagged.
UNSAFE = {c for c in CLASSES if c not in {"safe_driving", "checking_mirror"}}
