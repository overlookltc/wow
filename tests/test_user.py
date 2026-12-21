import pytest
from ai_novel.user.service import UserService
from ai_novel.user.models import UserInteraction
from tests._pg_helpers import create_project


def test_get_or_create_user(pg_pool):
    svc = UserService()
    u = svc.get_or_create_user("u1")
    assert u.user_id == "u1"
    assert u.nickname == "A Quiet Reader"

    u2 = svc.get_or_create_user("u1")
    assert u2.user_id == "u1"


def test_update_and_get_progress(pg_pool):
    create_project("p1")
    svc = UserService()
    svc.get_or_create_user("u1")
    p = svc.update_progress("u1", "p1", 3, "第三章", 45)
    assert p.current_chapter_seq == 3
    assert p.percent == 45

    fetched = svc.get_progress("u1", "p1")
    assert fetched is not None
    assert fetched.current_chapter_title == "第三章"


def test_progress_not_found(pg_pool):
    svc = UserService()
    assert svc.get_progress("u1", "px") is None


def test_record_and_list_interactions(pg_pool):
    create_project("p1")
    svc = UserService()
    svc.get_or_create_user("u1")
    ix = UserInteraction(
        user_id="u1",
        interaction_type="plot_choice",
        project_id="p1",
        chapter_seq=2,
        poll_id="c1",
        choice_id="opt_a",
    )
    svc.record_interaction(ix)
    items = svc.list_interactions("u1")
    assert len(items) == 1
    assert items[0].choice_id == "opt_a"


def test_submit_feedback(pg_pool):
    svc = UserService()
    svc.get_or_create_user("u1")
    fb = svc.submit_feedback("u1", "很好看")
    assert fb.user_id == "u1"
    assert fb.content == "很好看"


def test_subscription_toggle(pg_pool):
    create_project("p1")
    svc = UserService()
    svc.get_or_create_user("u1")
    sub = svc.set_subscription("u1", "p1", True)
    assert sub.enabled is True

    fetched = svc.get_subscription("u1", "p1")
    assert fetched is not None
    assert fetched.enabled is True

    svc.set_subscription("u1", "p1", False)
    fetched2 = svc.get_subscription("u1", "p1")
    assert fetched2 is not None
    assert fetched2.enabled is False


def test_subscription_not_found(pg_pool):
    svc = UserService()
    assert svc.get_subscription("u1", "px") is None


def test_user_store_rejects_path_traversal_user_id(pg_pool):
    svc = UserService()
    with pytest.raises(ValueError, match="invalid path segment"):
        svc.get_or_create_user("../../../../outside")


def test_user_store_rejects_path_traversal_progress_ids(pg_pool):
    svc = UserService()
    with pytest.raises(ValueError, match="invalid path segment"):
        svc.update_progress("u1", "../escape", 3, "第三章", 45)
