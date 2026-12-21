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
            print("\n  故事核心为必填项，已取消。")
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
        print("  ║       AI Novel Wizard · 创作向导             ║")
        print("  ╚══════════════════════════════════════════════╝")
        print()
        print("  我们将分 5 个阶段收集你的创作信息。")
        print("  只有第 1 阶段是必填的。")
        print()
        print("  随时可以按 [s] 跳过当前阶段，按 [q] 退出。")
        print("  你提供的信息越多，生成质量越高。")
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
        self._print_header(1, 5, "故事核心 (Story Seed)")
        print("  请用一段话描述你想创作的故事。")
        print("  可以包含：主角是谁、核心冲突、故事反转或悬念。")
        print()
        print("  示例:")
        print("    独立记者顾深调查连环失踪案，发现所有失踪者")
        print("    都曾是他采访过的对象，而他自己也是名单上的下一个。")
        print()
        print("    患有感官统合失调症的侦探Q，能尝到别人情绪的味道。")
        print("    当他开始调查与自己记忆空白相关的连环谋杀案时，")
        print("    发现凶手似乎比他更了解自己的能力极限。")
        print()
        print("  " + "\u2500" * 25)
        seed = self._multiline_input("  \u2192 ")
        self._abort_if_quit()
        if self._take_skip():
            return
        if seed and seed.strip():
            self.profile.story_seed = seed.strip()

    def _stage_2_genre(self) -> None:
        self._print_header(2, 5, "类型与风格 (Genre & Tone)")
        genre = self._prompt_choice(
            "一级类型",
            self._suggest("genre", "故事的一级类型", [
                "悬疑推理", "犯罪惊悚", "心理悬疑", "奇幻史诗",
                "科幻", "言情", "历史", "武侠", "青春校园", "自行输入",
            ]),
            allow_skip=True,
        )
        if genre is None:
            return
        self.profile.genre = genre
        sub = self._prompt_choice(
            "子类型",
            self._suggest(
                "sub_genre",
                f"故事的一级类型是 {genre}。推荐最匹配的子类型（1-3个词）：",
                self._default_subgenres(genre),
            ),
            allow_skip=True,
        )
        if sub:
            self.profile.sub_genre = sub
        tone = self._prompt_choice(
            "基调",
            self._suggest("tone", "适合这个故事的叙事基调（1-2个词）：",
                          ["冷峻/黑暗", "紧张/悬疑", "幽默/轻松", "温馨治愈", "史诗/宏大", "自行输入"]),
            allow_skip=True,
        )
        if tone:
            self.profile.tone = tone
        pov = self._prompt_choice(
            "视角",
            ["第三人称有限（聚焦主角）", "第一人称", "第三人称全知", "自行输入"],
            allow_skip=True,
        )
        if pov:
            self.profile.pov = pov
        structure = self._prompt_choice(
            "叙事结构",
            self._suggest("structure_mode", "适合这个故事的叙事结构：",
                          ["单元剧（3-5章一个案件/事件）", "连续长篇（单主线贯穿）",
                           "单元+主线混合", "自行输入"]),
            allow_skip=True,
        )
        if structure:
            self.profile.structure_mode = structure

    def _stage_3_world(self) -> None:
        self._print_header(3, 5, "世界观 (World Setting)")
        setting = self._prompt_choice(
            "时代/世界类型",
            self._suggest("setting_type", "最适合这个故事的世界类型：",
                          ["现代都市", "近未来（10-50年后）", "架空历史", "异世界奇幻",
                           "赛博朋克", "当代校园", "自行输入"]),
            allow_skip=True,
        )
        if setting is None:
            return
        self.profile.setting_type = setting
        atmosphere = self._prompt_choice(
            "氛围关键词",
            self._suggest("atmosphere", "描述这个世界的氛围（1-3个词）：",
                          ["潮湿灰暗的工业城市", "繁华冷漠的金融中心", "古老神秘的封闭小镇",
                           "阳光明媚的校园", "荒芜破败的战后废墟", "自行输入"]),
            allow_skip=True,
        )
        if atmosphere:
            self.profile.atmosphere = atmosphere
        locations = self._prompt_choice(
            "核心场景",
            self._suggest("locations", "故事的核心场景或地域（1-2句话描述）：", []),
            allow_skip=True,
        )
        if locations:
            self.profile.location_hints = locations
        tech = self._prompt_choice(
            "科技/魔法水平",
            self._suggest("tech_level", "世界的科技或魔法水平（1-2个词）：",
                          ["当代水平", "略高于当代（近未来）", "中古/冷兵器", "高魔幻", "自行输入"]),
            allow_skip=True,
        )
        if tech:
            self.profile.tech_level = tech

    def _stage_4_narrative(self) -> None:
        self._print_header(4, 5, "叙事结构 (Narrative)")
        print("  以下信息将决定小说的篇幅和节奏。")
        print("  不确定可以跳过，系统将使用默认值。")
        print()
        vol = self._prompt_number("计划卷数", "（每卷建议 8-20 章）", 1, 10, default=3)
        self._abort_if_quit()
        if self._take_skip():
            return
        if vol is not None:
            self.profile.volume_count = vol
        cpv = self._prompt_number("每卷章数", "（每章约 2000 字）", 5, 50, default=12)
        self._abort_if_quit()
        if self._take_skip():
            return
        if cpv is not None:
            self.profile.chapters_per_volume = cpv
        ending = self._prompt_choice(
            "结局类型",
            ["闭合式（主线彻底完结）", "开放式（留有悬念和想象空间）",
             "系列化（为续集或下一季留下钩子）", "自行输入"],
            allow_skip=True,
        )
        if ending:
            self.profile.ending_type = ending

    def _stage_5_characters(self) -> None:
        self._print_header(5, 5, "角色设定 (Characters)")
        print("  这是影响生成质量最关键的阶段。")
        print("  至少建议填写主角概念。")
        print()
        protag = self._prompt_free_input(
            "主角一句话概念",
            "例如: 一个能尝到情绪味道的联觉侦探，他破案越多感官越接近崩溃",
        )
        self._abort_if_quit()
        if self._take_skip():
            return
        if protag:
            self.profile.protagonist_concept = protag
        flaw = self._prompt_free_input(
            "主角核心缺陷/矛盾",
            "例如: 他为破案付出的代价是永久感官损伤，且无法维持亲密关系",
        )
        self._abort_if_quit()
        if self._take_skip():
            return
        if flaw:
            self.profile.protagonist_flaw = flaw
        antag = self._prompt_free_input(
            "对手/反派概念（如果有）",
            "例如: 一个精通心理操控的前精神科医生，正在测试Q的人体极限",
        )
        self._abort_if_quit()
        if self._take_skip():
            return
        if antag:
            self.profile.antagonist_concept = antag
        supp = self._prompt_number("核心配角数量", "（主角之外的队友、对手、导师等）", 0, 20, default=3)
        self._abort_if_quit()
        if self._take_skip():
            return
        if supp is not None:
            self.profile.supporting_count = supp
        rel = self._prompt_free_input(
            "核心关系类型（可选）",
            "例如: 亦敌亦友的警探搭档、镜像宿敌、师徒传承",
        )
        self._abort_if_quit()
        if self._take_skip():
            return
        if rel:
            self.profile.core_relationship = rel
        self._derive_character_roles()

    def _default_character_role_suggestions(self) -> list[dict[str, str]]:
        return [
            {"type": "导师/引路人", "why": "提供经验、线索与价值参照", "example": "退休老刑警在关键时刻点破线索"},
            {"type": "搭档/盟友", "why": "与主角并肩行动并形成互动", "example": "性格互补的搭档共同查案"},
            {"type": "对手/竞争者", "why": "制造压力与持续冲突", "example": "理念相左的同行处处抢先一步"},
            {"type": "情感纽带", "why": "承载主角的私人动机与软肋", "example": "等待主角回家的家人"},
            {"type": "信息提供者", "why": "推动调查与情节转折", "example": "掌握内幕消息的线人"},
        ]

    def _derive_character_roles(self) -> None:
        prompt = f"""你是一位经验丰富的类型小说编辑。请根据以下信息，分析这个故事需要哪些角色类型。

故事核心: {self.profile.story_seed}
类型: {self.profile.genre or '未知'}
主角: {self.profile.protagonist_concept or '未知'}
反派: {self.profile.antagonist_concept or '未知'}

列出这个故事通常需要的 4-6 个角色类型（不包括主角和反派本身）。
每个角色类型提供: type(角色类型名称), why(为什么需要这个角色, 20字内), example(一句话示例)

输出 JSON 数组:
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
            print("  LLM 分析: 你的故事可能需要以下角色类型:\n")
            for i, s in enumerate(self.profile.character_suggestions, 1):
                print(f"  [{i}] {s.get('type', '?')}")
                print(f"      需要原因: {s.get('why', '?')}")
                print(f"      示例: {s.get('example', '?')}")
                print()
            print("  这些建议将传给 Agent，你不需要额外操作。")

    def _stage_6_review(self) -> None:
        while True:
            report = self.profile.stage_completeness()
            self._print_header(6, 5, "Review")
            score = self.profile.completeness_score()
            bar = self._score_bar(score, 14)
            print(f"  总完整度: {bar} {score:.0%}")
            print()
            for name, (s, missing) in report.items():
                color = "\U0001f7e2" if s >= 0.7 else "\U0001f7e1" if s >= 0.3 else "\U0001f534"
                sub_bar = self._score_bar(s, 10)
                print(f"  {color} {sub_bar} {name}")
                for m in missing:
                    print(f"       \u26a0  {m}")
            print()
            action = input("  [c] 确认开始  [r1-r5] 回到某阶段修改  [q] 退出\n  \u2192 ").strip().lower()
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
                        print(f"  无效选项: {action}")
                except ValueError:
                    print(f"  无效选项: {action}")
            else:
                print(f"  无效选项: {action}")

    def _reedit_stage(self, n: int) -> None:
        if n == 1:
            original = self.profile.story_seed
            self.profile.story_seed = ""
            self._stage_1_story_seed()
            if not self.profile.story_seed.strip():
                self.profile.story_seed = original if original.strip() else "\uff08\u5f85\u8865\u5145\uff09"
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
        if "\u81ea\u884c\u8f93\u5165" not in cleaned:
            cleaned.append("\u81ea\u884c\u8f93\u5165")
        return cleaned

    def _suggest(self, context: str, instruction: str, fallback: list[str]) -> list[str]:
        fallback_options = self._with_self_input(list(fallback))
        if not self.profile.story_seed:
            return fallback_options
        prompt = f"""基于以下创作信息，为「{instruction}」生成 3-4 个最匹配的选项。每个选项应是一句话，简洁明了。

故事: {self.profile.story_seed}
已有设定: genre={self.profile.genre}, tone={self.profile.tone}, setting={self.profile.setting_type}

输出 JSON: {{"options": ["选项1", "选项2", "选项3"]}}
只输出 JSON，不要其他文字。"""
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
        if "\u60ac\u7591" in g:
            return ["\u672c\u683c\u63a8\u7406\uff08\u903b\u8f91\u89e3\u8c1c\uff09", "\u793e\u4f1a\u6d3e\uff08\u5173\u6ce8\u793e\u4f1a\u95ee\u9898\uff09", "\u53d8\u683c\u63a8\u7406\uff08\u8d85\u5e38\u8981\u7d20\uff09", "\u81ea\u884c\u8f93\u5165"]
        if "\u72af\u7f6a" in g:
            return ["\u8fde\u73af\u6740\u624b", "\u8b66\u532a\u5bf9\u6297", "\u9ed1\u5e2e/\u9ed1\u8272\u7535\u5f71", "\u81ea\u884c\u8f93\u5165"]
        if "\u5947\u5e7b" in g:
            return ["\u9ad8\u9b54\u53f2\u8bd7", "\u4f4e\u9b54\u5199\u5b9e", "\u90fd\u5e02\u5947\u5e7b", "\u81ea\u884c\u8f93\u5165"]
        if "\u79d1\u5e7b" in g:
            return ["\u786c\u79d1\u5e7b", "\u8d5b\u535a\u670b\u514b", "\u592a\u7a7a\u6b4c\u5267", "\u81ea\u884c\u8f93\u5165"]
        if "\u6821\u56ed" in g or "\u9752\u6625" in g:
            return ["\u6e29\u99a8\u6cbb\u6108", "\u9752\u6625\u75db\u611f", "\u70ed\u8840\u6210\u957f", "\u81ea\u884c\u8f93\u5165"]
        return ["\u81ea\u884c\u8f93\u5165"]

    def _prompt_choice(self, label: str, options: list[str], allow_skip: bool = False) -> str | None:
        print(f"  [{label}]")
        if not options:
            return self._prompt_free_input_no_label("  \u2192 ")
        for i, opt in enumerate(options, 1):
            if opt == "\u81ea\u884c\u8f93\u5165":
                print(f"  [{i}] \u81ea\u884c\u8f93\u5165")
            else:
                print(f"  [{i}] {opt}")
        skip_hint = " / [s] \u8df3\u8fc7" if allow_skip else ""
        hint = f"  \u8f93\u5165\u5e8f\u53f7 (1-{len(options)}{skip_hint})" + " \u2192 "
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
                    if options[idx - 1] == "\u81ea\u884c\u8f93\u5165":
                        val = input("  \u81ea\u884c\u8f93\u5165 \u2192 ").strip()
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
            skip_hint = " 或 s" if allow_skip else ""
            print(f"  无效选项，请输入 1-{len(options)}{skip_hint}")

    def _prompt_free_input(self, label: str, example: str = "") -> str | None:
        print(f"  [{label}]")
        if example:
            print(f"  \u793a\u4f8b: {example}")
        ans = input("  (\u7559\u7a7a\u8df3\u8fc7) \u2192 ").strip()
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
        ans = input(f"  (\u9ed8\u8ba4 {default}, \u7559\u7a7a\u8df3\u8fc7) \u2192 ").strip()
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
            print(f"  \u8f93\u5165\u8d85\u51fa\u8303\u56f4 ({min_val}-{max_val})\uff0c\u4f7f\u7528\u9ed8\u8ba4\u503c {default}")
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
