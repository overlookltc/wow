"""One chapter increments absence once, no matter how many people appear."""
from ai_novel.memory.character_graph import CharacterGraph


def test_two_appearances_in_one_chapter_increment_absent_once():
    graph = CharacterGraph()
    graph.get_or_create_node("CHAR_A", "甲")
    graph.get_or_create_node("CHAR_B", "乙")
    graph.get_or_create_node("CHAR_C", "丙")

    graph.add_appearance("CHAR_A", "CH_010", role="lead")
    graph.add_appearance("CHAR_B", "CH_010", role="supporting")

    assert graph.get_node("CHAR_A").lifecycle.chapters_since_last == 0
    assert graph.get_node("CHAR_B").lifecycle.chapters_since_last == 0
    assert graph.get_node("CHAR_C").lifecycle.chapters_since_last == 1
    assert graph.get_node("CHAR_A").lifecycle.last_appearance == "CH_010"
    assert graph.get_node("CHAR_B").lifecycle.last_appearance == "CH_010"


def test_appearance_clears_dormancy_warning_for_who_showed_up():
    graph = CharacterGraph()
    graph.get_or_create_node("CHAR_A", "甲")
    late = graph.get_or_create_node("CHAR_B", "乙")
    late.lifecycle.chapters_since_last = 29
    warned = graph.get_or_create_node("CHAR_D", "丁")
    warned.lifecycle.chapters_since_last = 40
    warned.lifecycle.dormancy_warning = True

    graph.add_appearance("CHAR_A", "CH_040")
    graph.add_appearance("CHAR_B", "CH_040")

    node_b = graph.get_node("CHAR_B").lifecycle
    assert node_b.chapters_since_last == 0
    assert node_b.dormancy_warning is False

    graph.add_appearance("CHAR_D", "CH_041")
    node_d = graph.get_node("CHAR_D").lifecycle
    assert node_d.chapters_since_last == 0
    assert node_d.dormancy_warning is False
