"""intern_alert.py: keyword-driven event classification from InternVL's
free-text scene description, used only in live ("single" buffer) mode.

The live webcam feed posts single frames, and a single frame carries too
few frames for videomae/xclip/action_fusion to classify -- determine_event_type()
in main.py returns None for kind != "clip", so a live frame never produces
an events.detected record on its own. InternVL still runs on every frame,
though, and its one-sentence description is often enough to catch an obvious
emergency in the live view: a person on the ground, a visible weapon,
fire/smoke.

classify_internvl_text() matches that text against a small set of
per-event-type phrase groups and returns the first event_type whose group
matches, or None. Deliberately plain case-insensitive substring matching
with a light negation guard, not NLP -- the prompt is operator-controlled
and there are only three categories.

Mapping (per the request this was built from):
  - fall / laying down / collapsed / on the ground -> "fall"
  - gun / knife / weapon / fighting                -> "fight"
  - fire / explosion / smoke                       -> "fire"
"""

import re

# (event_type, [lowercased phrases]) -- a hit on any phrase in a group
# selects that event_type. Checked in list order, so the more severe /
# less ambiguous groups come first (a "man with a knife who fell" reads as
# "fight", not "fall").
PHRASE_GROUPS = [
    ("fire", [
        "fire", "flame", "flames", "blaze", "blazing", "wildfire",
        "smoke", "smoky", "smoke-filled", "billowing smoke",
        "explosion", "explosions", "explode", "exploding", "exploded",
        "blast", "detonation", "on fire", "burning", "ablaze", "in flames",
    ]),
    ("fight", [
        "gun", "guns", "gunman", "pistol", "handgun", "revolver", "rifle",
        "shotgun", "firearm", "firearms",
        "knife", "knives", "blade", "machete", "dagger", "switchblade",
        "weapon", "weapons", "armed", "brandishing",
        "fight", "fighting", "fights", "brawl", "brawling", "punch",
        "punching", "assault", "assaulting", "attacking", "beating",
        "physical altercation", "hand-to-hand",
    ]),
    ("fall", [
        "fall", "falls", "fallen", "falling", "fell",
        "collapse", "collapsed", "collapsing",
        "lying on the ground", "lying on the floor", "lying motionless",
        "laying on the ground", "laying on the floor",
        "lying down", "laying down", "sprawled",
        "on the ground", "on the floor", "slumped",
        "unconscious", "motionless", "passed out",
    ]),
]

# Skip a phrase hit when one of these appears just before it in the same
# clause ("no fire", "not fighting", "without a weapon"). Cheap guard, not a
# real parser -- only looks at a short window ending at the phrase.
_NEGATORS = (
    "no ", "not ", "n't ", "without ", "absence of ", "free of ",
    "nothing ", "nobody ", "no one ", "no-one ", "none of ",
)

# Clause boundaries the negation window is cut at, so a negation in an
# earlier clause ("there is no fire; a man fell") doesn't mask a later hit.
_CLAUSE_SPLIT = re.compile(r"[.,;:!?]| but | and | while | as | though ")


def _phrase_hit(text, phrase):
    """True if `phrase` occurs in `text` (already lowercased) at least once
    without an immediately preceding negator in the same clause.
    """
    idx = text.find(phrase)
    while idx != -1:
        window = _CLAUSE_SPLIT.split(text[:idx])[-1][-28:]
        if not any(neg in window for neg in _NEGATORS):
            return True
        idx = text.find(phrase, idx + len(phrase))
    return False


def classify_internvl_text(text):
    """Return (event_type, matched_phrase) for the first phrase group in
    PHRASE_GROUPS that matches `text`, else (None, None). Case-insensitive
    with the _phrase_hit() negation guard.
    """
    if not text or not isinstance(text, str):
        return None, None
    lowered = text.lower()
    for event_type, phrases in PHRASE_GROUPS:
        for phrase in phrases:
            if _phrase_hit(lowered, phrase):
                return event_type, phrase
    return None, None


if __name__ == "__main__":
    _CASES = [
        ("A man is lying motionless on the floor of the corridor.", "fall"),
        ("A person suddenly collapses near the entrance.", "fall"),
        ("Two men are fighting and one is holding a knife.", "fight"),
        ("An armed individual points a handgun at the counter.", "fight"),
        ("Thick black smoke and flames are coming from the building.", "fire"),
        ("A large explosion goes off in the parking lot.", "fire"),
        ("People are calmly walking through the lobby.", None),
        ("There is no fire or smoke visible in the room.", None),
        ("The scene shows a normal office, nobody has fallen.", None),
    ]
    _ok = True
    for _text, _want in _CASES:
        _got, _phrase = classify_internvl_text(_text)
        _status = "ok" if _got == _want else "FAIL"
        if _got != _want:
            _ok = False
        print(f"[{_status}] want={_want!r:16} got={_got!r:16} match={_phrase!r:20} :: {_text}")
    raise SystemExit(0 if _ok else 1)
