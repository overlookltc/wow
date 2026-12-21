from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Callable

from ai_novel.models import EnhancedDirection
from ai_novel.utils import extract_json

logger = logging.getLogger(__name__)

LLMType = Callable[[str], str]


def _invoke(llm: LLMType, prompt: str) -> str:
    if callable(llm) and not hasattr(llm, "invoke"):
        return str(llm(prompt))
    return str(llm.invoke(prompt))


_extract_json = extract_json

CUSTOM_OPTION = "Type my own"
# First match wins, so the more specific names come first.
_SUBGENRES = (
    ("mystery", ("Cozy mystery", "Police procedural", "Amateur sleuth", "Locked room")),
    ("thriller", ("Psychological thriller", "Domestic suspense", "Legal thriller", "Spy thriller")),
    ("romantasy", ("Fae court", "Enemies to lovers", "Academy romantasy")),
    ("romance", ("Small-town romance", "Romantic comedy", "Second chance", "Historical romance")),
    ("fantasy", ("Epic fantasy", "Cozy fantasy", "Urban fantasy", "Dark fantasy")),
    ("science fiction", ("Space opera", "Cyberpunk", "First contact", "Post-apocalyptic")),
    ("litrpg", ("Progression fantasy", "Dungeon core", "System apocalypse")),
    ("horror", ("Haunted house", "Folk horror", "Psychological horror")),
    ("young adult", ("Coming of age", "YA fantasy", "YA contemporary")),
)


class InitWizard:
    def __init__(self, llm: Any):
        self.llm = llm
        self.profile = EnhancedDirection()
        self._quit_requested = False
        self._skip_requested = False

    def _abort_if_quit(self) -> None:
        if self._quit_requested:
            self._quit_requested = False
            raise SystemExit(0)

    def _take_skip(self) -> bool:
        skip = self._skip_requested
        self._skip_requested = False
        return skip

    def run(self) -> EnhancedDirection:
        from ai_novel.cli import LLMNotConfiguredError, MissingLLM

        if isinstance(self.llm, MissingLLM) and os.environ.get("AI_NOVEL_FAKE_LLM") != "1":
            raise LLMNotConfiguredError(
                "DEEPSEEK_API_KEY is not set; refusing to start the interactive wizard. "
                "Set the key in .env (or AI_NOVEL_FAKE_LLM=1 for a local demo only)."
            )
        self._print_welcome()
        self._stage_1_story_seed()
        self._abort_if_quit()
        if not self.profile.story_seed.strip():
            print("\n  A story idea is required. Canceled.")
            raise SystemExit(0)
        self._stage_2_genre()
        self._stage_3_world()
        self._stage_4_narrative()
        self._stage_5_characters()
        self._stage_6_review()
        return self.profile

    def _print_welcome(self) -> None:
        print()
        print("  ╔══════════════════════════════════════════════╗")
        print("  ║       AI Novel Wizard                        ║")
        print("  ╚══════════════════════════════════════════════╝")
        print()
        print("  Five short stages collect what you want to write.")
        print("  Only stage 1 is required.")
        print()
        print("  Type s to skip a question or stage, or q to quit.")
        print("  The more you tell us, the better the result.")
        print()

    def _print_header(self, num: int, total: int, title: str = "") -> None:
        print()
        print("  ╔══════════════════════════════════════════════╗")
        print(f"  ║     Stage {num}/{total} · {title:<30s} ║")
        print("  ╚══════════════════════════════════════════════╝")
        print()

    def _score_bar(self, score: float, width: int = 10) -> str:
        filled = round(score * width)
        return "\u2588" * filled + "\u2591" * (width - filled)

    def _stage_1_story_seed(self) -> None:
        self._print_header(1, 5, "Story Idea")
        print("  Describe the story you want in one paragraph.")
        print("  Who is it about, what is the conflict, and what is the twist or mystery?")
        print()
        print("  Examples:")
        print("    A freelance reporter looks into a string of disappearances and finds")
        print("    that he once interviewed every victim, and that he is next on the list.")
        print()
        print("    A burned-out baker inherits her aunt's island inn and a guest book")
        print("    signed by people who died before they checked in. The only person who")
        print("    can explain it is the rival who wants to buy her out.")
        print()
        print("  " + "\u2500" * 25)
        seed = self._multiline_input("  \u2192 ")
        self._abort_if_quit()
        if self._take_skip():
            return
        if seed and seed.strip():
            self.profile.story_seed = seed.strip()

    def _stage_2_genre(self) -> None:
        self._print_header(2, 5, "Genre & Tone")
        genre = self._prompt_choice(
            "Genre",
            self._suggest("genre", "the story's main genre", [
                "Mystery", "Thriller", "Romance", "Romantasy", "Epic Fantasy", "Urban Fantasy",
                "Science Fiction", "LitRPG", "Horror", "Historical Fiction", "Young Adult",
            ]),
            allow_skip=True,
        )
        if genre is None:
            return
        self.profile.genre = genre
        sub = self._prompt_choice(
            "Sub-genre",
            self._suggest(
                "sub_genre",
                f"the best sub-genre for a {genre} story (1 to 3 words)",
                self._default_subgenres(genre),
            ),
            allow_skip=True,
        )
        if sub:
            self.profile.sub_genre = sub
        tone = self._prompt_choice(
            "Tone",
            self._suggest("tone", "the narrative tone (1 or 2 words)",
                          ["Dark and gritty", "Tense", "Funny and light", "Warm and cozy", "Sweeping"]),
            allow_skip=True,
        )
        if tone:
            self.profile.tone = tone
        pov = self._prompt_choice(
            "Point of view",
            ["Third person limited (stays with the protagonist)", "First person",
             "Multiple third person limited", "Omniscient", CUSTOM_OPTION],
            allow_skip=True,
        )
        if pov:
            self.profile.pov = pov
        structure = self._prompt_choice(
            "Structure",
            self._suggest("structure_mode", "the best structure for this story",
                          ["Episodic (one case or event every 3 to 5 chapters)", "One continuous plot",
                           "Episodes within a larger plot"]),
            allow_skip=True,
        )
        if structure:
            self.profile.structure_mode = structure

    def _stage_3_world(self) -> None:
        self._print_header(3, 5, "World")
        setting = self._prompt_choice(
            "Setting",
            self._suggest("setting_type", "the best setting for this story",
                          ["Contemporary city", "Small town", "Near future (10 to 50 years)", "Alternate history",
                           "Secondary-world fantasy", "Cyberpunk", "Campus"]),
            allow_skip=True,
        )
        if setting is None:
            return
        self.profile.setting_type = setting
        atmosphere = self._prompt_choice(
            "Atmosphere",
            self._suggest("atmosphere", "the atmosphere of this world (a short phrase)",
                          ["A gray, rain-soaked industrial city", "A glittering, indifferent financial district",
                           "An old town that keeps its secrets", "A sunlit coastal community",
                           "Ruins after a long war"]),
            allow_skip=True,
        )
        if atmosphere:
            self.profile.atmosphere = atmosphere
        locations = self._prompt_choice(
            "Main locations",
            self._suggest("locations", "the story's main locations (1 or 2 sentences)", []),
            allow_skip=True,
        )
        if locations:
            self.profile.location_hints = locations
        tech = self._prompt_choice(
            "Technology or magic",
            self._suggest("tech_level", "the world's level of technology or magic (a few words)",
                          ["Present day", "Slightly ahead of today", "Medieval", "High magic"]),
            allow_skip=True,
        )
        if tech:
            self.profile.tech_level = tech

    def _stage_4_narrative(self) -> None:
        self._print_header(4, 5, "Narrative")
        print("  These answers set the length and pace of the novel.")
        print("  Skip anything you are unsure of to use the default.")
        print()
        vol = self._prompt_number("Volumes", "(8 to 20 chapters each works well)", 1, 10, default=3)
        self._abort_if_quit()
        if self._take_skip():
            return
        if vol is not None:
            self.profile.volume_count = vol
        cpv = self._prompt_number("Chapters per volume", "(about 2,000 words each)", 5, 50, default=12)
        self._abort_if_quit()
        if self._take_skip():
            return
        if cpv is not None:
            self.profile.chapters_per_volume = cpv
        ending = self._prompt_choice(
            "Ending",
            ["Closed (the main plot is fully resolved)", "Open (some questions stay unanswered)",
             "Series (sets up a sequel)", CUSTOM_OPTION],
            allow_skip=True,
        )
        if ending:
            self.profile.ending_type = ending

    def _stage_5_characters(self) -> None:
        self._print_header(5, 5, "Characters")
        print("  This stage affects quality the most.")
        print("  Try to describe at least the protagonist.")
        print()
        protag = self._prompt_free_input(
            "Protagonist in one sentence",
            "a detective who tastes other people's emotions and loses a little of his senses with every case",
        )
        self._abort_if_quit()
        if self._take_skip():
            return
        if protag:
            self.profile.protagonist_concept = protag
        flaw = self._prompt_free_input(
            "Protagonist's flaw or contradiction",
            "he solves everyone's problems so that nobody asks about his",
        )
        self._abort_if_quit()
        if self._take_skip():
            return
        if flaw:
            self.profile.protagonist_flaw = flaw
        antag = self._prompt_free_input(
            "Antagonist (if any)",
            "a former psychiatrist who treats the detective as an experiment",
        )
        self._abort_if_quit()
        if self._take_skip():
            return
        if antag:
            self.profile.antagonist_concept = antag
        supp = self._prompt_number("Supporting characters", "(allies, rivals, mentors)", 0, 20, default=3)
        self._abort_if_quit()
        if self._take_skip():
            return
        if supp is not None:
            self.profile.supporting_count = supp
        rel = self._prompt_free_input(
            "Core relationship (optional)",
            "rivals who need each other, a mentor with a secret, estranged sisters",
        )
        self._abort_if_quit()
        if self._take_skip():
            return
        if rel:
            self.profile.core_relationship = rel
        self._derive_character_roles()

    def _default_character_role_suggestions(self) -> list[dict[str, str]]:
        return [
            {"type": "Mentor", "why": "offers experience and a standard to measure up to", "example": "a retired detective who spots what everyone missed"},
            {"type": "Partner", "why": "acts alongside the protagonist and argues with them", "example": "a by-the-book partner paired with a rule breaker"},
            {"type": "Rival", "why": "keeps up the pressure", "example": "a colleague who is always one step ahead"},
            {"type": "Emotional anchor", "why": "gives the protagonist something to lose", "example": "a daughter who has stopped returning calls"},
            {"type": "Source", "why": "brings in information that turns the plot", "example": "a clerk who knows where the records went"},
        ]

    def _derive_character_roles(self) -> None:
        prompt = f"""You are an experienced editor of genre fiction for US readers. Suggest the character roles this story needs.

Story idea: {self.profile.story_seed}
Genre: {self.profile.genre or 'unknown'}
Protagonist: {self.profile.protagonist_concept or 'unknown'}
Antagonist: {self.profile.antagonist_concept or 'unknown'}

List 4 to 6 roles, not counting the protagonist and the antagonist. For each give:
type (name of the role), why (why the story needs it, at most 12 words), example (one sentence).
Write in American English even if the story idea is in another language.

Output a JSON array:
[{{"type": "...", "why": "...", "example": "..."}}, ...]"""
        suggestions: list[dict] = []
        try:
            raw = _invoke(self.llm, prompt)
            data = _extract_json(raw)
            if isinstance(data, list):
                suggestions = [d for d in data if isinstance(d, dict)]
        except Exception:
            logger.debug("character role suggestion failed; using defaults", exc_info=True)
        if not suggestions:
            suggestions = self._default_character_role_suggestions()
        self.profile.character_suggestions = suggestions
        if self.profile.character_suggestions:
            print()
            print("  " + "\u2500" * 25)
            print("  Your story may need these roles:\n")
            for i, s in enumerate(self.profile.character_suggestions, 1):
                print(f"  [{i}] {s.get('type', '?')}")
                print(f"      Why: {s.get('why', '?')}")
                print(f"      Example: {s.get('example', '?')}")
                print()
            print("  These suggestions are passed on automatically.")

    def _stage_6_review(self) -> None:
        while True:
            report = self.profile.stage_completeness()
            self._print_header(6, 5, "Review")
            score = self.profile.completeness_score()
            bar = self._score_bar(score, 14)
            print(f"  Completeness: {bar} {score:.0%}")
            print()
            for name, (s, missing) in report.items():
                color = "\U0001f7e2" if s >= 0.7 else "\U0001f7e1" if s >= 0.3 else "\U0001f534"
                sub_bar = self._score_bar(s, 10)
                print(f"  {color} {sub_bar} {name}")
                for m in missing:
                    print(f"       \u26a0  {m}")
            print()
            action = input("  [c] start  [r1-r5] go back to a stage  [q] quit\n  \u2192 ").strip().lower()
            if action == "c":
                break
            elif action == "q":
                raise SystemExit(0)
            elif action.startswith("r") and len(action) >= 2:
                try:
                    n = int(action[1:])
                    if 1 <= n <= 5:
                        self._reedit_stage(n)
                    else:
                        print(f"  Invalid option: {action}")
                except ValueError:
                    print(f"  Invalid option: {action}")
            else:
                print(f"  Invalid option: {action}")

    def _reedit_stage(self, n: int) -> None:
        if n == 1:
            original = self.profile.story_seed
            self.profile.story_seed = ""
            self._stage_1_story_seed()
            if not self.profile.story_seed.strip():
                self.profile.story_seed = original if original.strip() else "(to be added)"
        elif n == 2:
            self._stage_2_genre()
        elif n == 3:
            self._stage_3_world()
        elif n == 4:
            self._stage_4_narrative()
        elif n == 5:
            self._stage_5_characters()

    @staticmethod
    def _with_self_input(options: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in options:
            if isinstance(item, str):
                value = item.strip()
                if value and value not in cleaned:
                    cleaned.append(value)
        if CUSTOM_OPTION not in cleaned:
            cleaned.append(CUSTOM_OPTION)
        return cleaned

    def _suggest(self, context: str, instruction: str, fallback: list[str]) -> list[str]:
        fallback_options = self._with_self_input(list(fallback))
        if not self.profile.story_seed:
            return fallback_options
        prompt = f"""Suggest 3 or 4 options for {instruction}. Each option is a short phrase in American English, even if the story is in another language.

Story: {self.profile.story_seed}
Already chosen: genre={self.profile.genre}, tone={self.profile.tone}, setting={self.profile.setting_type}

Output only JSON: {{"options": ["<option>", "<option>", "<option>"]}}"""
        try:
            raw = _invoke(self.llm, prompt)
            data = _extract_json(raw)
            raw_options = data.get("options") if isinstance(data, dict) else None
            if isinstance(raw_options, list):
                cleaned = [
                    item.strip()
                    for item in raw_options
                    if isinstance(item, str) and item.strip()
                ]
                if cleaned:
                    return self._with_self_input(cleaned)
        except Exception:
            logger.debug("LLM suggestion failed for %s", context, exc_info=True)
        return fallback_options

    def _default_subgenres(self, genre: str) -> list[str]:
        g = genre.lower() if genre else ""
        for keyword, options in _SUBGENRES:
            if keyword in g:
                return [*options, CUSTOM_OPTION]
        return [CUSTOM_OPTION]

    def _prompt_choice(self, label: str, options: list[str], allow_skip: bool = False) -> str | None:
        print(f"  [{label}]")
        if not options:
            return self._prompt_free_input_no_label("  \u2192 ")
        for i, opt in enumerate(options, 1):
            print(f"  [{i}] {opt}")
        skip_hint = ", s to skip" if allow_skip else ""
        hint = f"  Enter a number (1-{len(options)}{skip_hint})" + " \u2192 "
        while True:
            raw = input(hint).strip()
            lowered = raw.lower()
            if lowered == "s" and allow_skip:
                print()
                return None
            if lowered == "q":
                raise SystemExit(0)
            try:
                idx = int(raw)
                if 1 <= idx <= len(options):
                    if options[idx - 1] == CUSTOM_OPTION:
                        val = input("  Your answer \u2192 ").strip()
                        print()
                        if val.lower() == "q":
                            raise SystemExit(0)
                        return val if val else None
                    print()
                    return options[idx - 1]
            except ValueError:
                if raw:
                    print()
                    return raw
            skip_hint = " or s" if allow_skip else ""
            print(f"  Invalid option. Enter 1-{len(options)}{skip_hint}.")

    def _prompt_free_input(self, label: str, example: str = "") -> str | None:
        print(f"  [{label}]")
        if example:
            print(f"  For example: {example}")
        ans = input("  (leave empty to skip) \u2192 ").strip()
        print()
        lowered = ans.lower()
        if lowered == "q":
            self._quit_requested = True
            return None
        if lowered == "s":
            self._skip_requested = True
            return None
        return ans if ans else None

    def _prompt_free_input_no_label(self, prompt: str) -> str | None:
        ans = input(prompt).strip()
        print()
        lowered = ans.lower()
        if lowered == "q":
            self._quit_requested = True
            return None
        if lowered == "s":
            self._skip_requested = True
            return None
        return ans if ans else None

    def _prompt_number(self, label: str, hint: str, min_val: int, max_val: int, default: int) -> int | None:
        print(f"  [{label}] {hint}")
        ans = input(f"  (default {default}, leave empty to use it) \u2192 ").strip()
        print()
        lowered = ans.lower()
        if lowered == "q":
            self._quit_requested = True
            return None
        if lowered == "s":
            self._skip_requested = True
            return None
        if not ans:
            return default
        try:
            val = int(ans)
            if min_val <= val <= max_val:
                return val
            print(f"  Out of range ({min_val}-{max_val}); using the default, {default}")
        except ValueError:
            pass
        return default

    def _multiline_input(self, prompt: str) -> str | None:
        print(f"{prompt}", end="")
        lines: list[str] = []
        first = True
        while True:
            line = input()
            stripped = line.strip()
            lowered = stripped.lower()
            if lowered == "q":
                self._quit_requested = True
                print()
                return None
            if first and lowered == "s":
                self._skip_requested = True
                print()
                return None
            if first and not stripped:
                continue
            first = False
            if stripped == "":
                break
            lines.append(line)
            print("  " * (len(prompt) // 4), end="")
        print()
        return " ".join(lines)
