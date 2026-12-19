"""Check the wording table: every paraphrase keeps the class's own word."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genyx.data.ucf101_paraphrases import UCF101_PARAPHRASES

#: The word that has to appear in every paraphrase of a class, so that a
#: caption always names the action it is paired with.
KEYWORDS: dict[str, tuple[str, ...]] = {
    "ApplyEyeMakeup": ("eye makeup", "makeup", "eyeshadow"),
    "ApplyLipstick": ("lipstick", "lip colour"),
    "Archery": ("arrow", "bow", "archer"),
    "BabyCrawling": ("crawl",),
    "BalanceBeam": ("balance beam", "beam"),
    "BandMarching": ("marching band", "band", "march"),
    "BaseballPitch": ("pitch", "baseball"),
    "Basketball": ("basketball",),
    "BasketballDunk": ("dunk",),
    "BenchPress": ("bench press", "bench"),
    "Biking": ("bicycle", "bike", "cycl"),
    "Billiards": ("billiards", "pool", "cue"),
    "BlowDryHair": ("hairdryer", "hair"),
    "BlowingCandles": ("candles", "candle"),
    "BodyWeightSquats": ("squat",),
    "Bowling": ("bowl",),
    "BoxingPunchingBag": ("punch", "bag", "boxer"),
    "BoxingSpeedBag": ("speed bag", "bag", "boxer"),
    "BreastStroke": ("breaststroke", "breast stroke"),
    "BrushingTeeth": ("teeth", "toothbrush"),
    "CleanAndJerk": ("clean and jerk", "jerk"),
    "CliffDiving": ("cliff",),
    "CricketBowling": ("cricket", "bowl"),
    "CricketShot": ("cricket", "bat"),
    "CuttingInKitchen": ("cut", "knife", "slic"),
    "Diving": ("div",),
    "Drumming": ("drum",),
    "Fencing": ("fenc", "sword", "blade"),
    "FieldHockeyPenalty": ("hockey", "penalty"),
    "FloorGymnastics": ("floor", "gymnast"),
    "FrontCrawl": ("crawl", "freestyle"),
    "FrisbeeCatch": ("frisbee",),
    "HammerThrow": ("hammer",),
    "JumpRope": ("rope", "jump", "skip"),
    "GolfSwing": ("golf",),
    "Haircut": ("hair",),
    "Hammering": ("hammer", "nail"),
    "HandstandPushups": ("handstand", "push"),
    "HandstandWalking": ("handstand", "walk"),
    "HeadMassage": ("massage", "scalp", "head"),
    "HighJump": ("high jump", "bar", "jump"),
    "HorseRace": ("horse", "race", "jockey"),
    "HorseRiding": ("horse", "rid"),
    "HulaHoop": ("hula hoop", "hoop"),
    "IceDancing": ("ice", "skate", "skater"),
    "JavelinThrow": ("javelin", "spear"),
    "JugglingBalls": ("juggl", "balls"),
    "JumpingJack": ("jumping jack", "jump"),
    "Kayaking": ("kayak", "paddle"),
    "Knitting": ("knit", "yarn", "needle"),
    "LongJump": ("long jump", "jump"),
    "Lunges": ("lunge",),
    "MilitaryParade": ("march", "parade", "soldier", "troop"),
    "Mixing": ("mix", "stir", "batter", "ingredient", "dough", "mixture"),
    "MoppingFloor": ("mop", "floor"),
    "Nunchucks": ("nunchuck",),
    "ParallelBars": ("parallel bar", "bars"),
    "PizzaTossing": ("pizza", "dough"),
    "PlayingCello": ("cello",),
    "PlayingDafli": ("dafli",),
    "PlayingDhol": ("dhol",),
    "PlayingFlute": ("flute",),
    "PlayingGuitar": ("guitar",),
    "PlayingPiano": ("piano", "keyboard"),
    "PlayingSitar": ("sitar",),
    "PlayingTabla": ("tabla",),
    "PlayingViolin": ("violin",),
    "PoleVault": ("pole", "vault"),
    "PommelHorse": ("pommel horse",),
    "PullUps": ("pull-up", "pull up", "bar"),
    "Rafting": ("raft",),
    "Punch": ("punch",),
    "PushUps": ("push-up", "push up"),
    "RockClimbingIndoor": ("climb",),
    "RopeClimbing": ("rope", "climb"),
    "Rowing": ("row", "oar"),
    "SalsaSpin": ("spin",),
    "ShavingBeard": ("shav", "razor", "beard"),
    "Shotput": ("shot put", "shot"),
    "SkateBoarding": ("skateboard",),
    "Skiing": ("ski",),
    "Skijet": ("jet ski", "jet"),
    "Skydiving": ("skydiv", "freefall", "parachute"),
    "SoccerJuggling": ("juggl", "ball", "foot"),
    "SoccerPenalty": ("penalty", "kick"),
    "StillRings": ("ring",),
    "SumoWrestling": ("sumo", "wrestl"),
    "Surfing": ("surf", "wave"),
    "Swing": ("swing",),
    "TableTennisShot": ("table tennis", "ping pong", "paddle"),
    "TaiChi": ("tai chi",),
    "TennisSwing": ("tennis",),
    "ThrowDiscus": ("discus",),
    "TrampolineJumping": ("trampoline",),
    "Typing": ("typ", "keyboard", "key"),
    "UnevenBars": ("uneven bar", "bars"),
    "VolleyballSpiking": ("volleyball", "spik"),
    "WalkingWithDog": ("dog",),
    "WallPushups": ("wall", "push"),
    "WritingOnBoard": ("write", "board", "marker"),
    "YoYo": ("yoyo", "yo-yo"),
}


def main() -> int:
    problems = 0
    for name, options in sorted(UCF101_PARAPHRASES.items()):
        keywords = KEYWORDS.get(name)
        if not keywords:
            print(f"{name}: no keyword list")
            problems += 1
            continue
        for option in options:
            lowered = option.lower()
            if not any(word in lowered for word in keywords):
                print(f"{name}: {option!r} names none of {keywords}")
                problems += 1
    print(f"{len(UCF101_PARAPHRASES)} classes, {problems} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
