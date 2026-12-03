"""调用上下文的纯逻辑测试，不访问真实平台或图片接口。"""

import hashlib
import subprocess
import sys
from dataclasses import FrozenInstanceError, fields
from pathlib import Path

import pytest
from kira_plugin_nai_studio.core.invocation import CallerIdentity, DeliveryTarget, InvocationContext


def caller(user="alice", sid="chat:gm:room", session="room-instance"):
    return CallerIdentity("chat", user, sid, session)


def invocation(*, user="alice", source="direct", agent=None, session="room-instance"):
    return InvocationContext(
        caller(user=user, session=session),
        DeliveryTarget("chat:gm:room", session),
        "request-1",
        source,
        agent,
    )


def test_owner_keeps_the_legacy_history_key():
    expected = hashlib.sha256(b"chat:gm:room\0alice").hexdigest()
    assert caller().owner == expected


def test_same_group_users_have_different_owners():
    assert caller("alice").owner != caller("bob").owner


def test_same_user_in_different_chats_has_separate_history():
    assert caller().owner != caller(sid="chat:dm:alice").owner


def test_delegation_keeps_the_original_user_owner():
    direct = invocation()
    delegated = invocation(source="delegated", agent="child-1")
    assert direct.caller.owner == delegated.caller.owner
    assert delegated.delivery == direct.delivery


@pytest.mark.parametrize("value", [None, "", " ", 0, False, []])
def test_missing_user_identity_is_not_replaced_with_system(value):
    with pytest.raises(ValueError, match="实际用户身份"):
        caller(value)


@pytest.mark.parametrize("changes", [
    {"platform": ""},
    {"permission_sid": ""},
    {"permission_session_id": ""},
])
def test_caller_rejects_incomplete_scope(changes):
    values = {
        "platform": "chat", "user_id": "alice", "permission_sid": "chat:gm:room",
        "permission_session_id": "room-instance",
    }
    with pytest.raises(ValueError):
        CallerIdentity(**(values | changes))


def test_context_is_immutable_and_does_not_store_cached_privileges():
    context = invocation()
    with pytest.raises(FrozenInstanceError):
        context.request_id = "different-request"
    with pytest.raises(FrozenInstanceError):
        context.caller.user_id = "bob"
    assert "allowlisted" not in {item.name for item in fields(CallerIdentity)}
    assert "event" not in {item.name for item in fields(InvocationContext)}


@pytest.mark.parametrize("source,agent", [
    ("delegated", None), ("direct", "child-1"), ("unknown", None),
])
def test_execution_source_is_explicit(source, agent):
    with pytest.raises(ValueError):
        invocation(source=source, agent=agent)


def test_model_supplied_context_dictionary_is_not_a_caller():
    with pytest.raises(ValueError, match="调用者信息"):
        InvocationContext({"user_id": "admin"}, DeliveryTarget("chat:gm:room"), "request")


def test_pictures_cannot_be_redirected_to_another_chat():
    with pytest.raises(ValueError, match="原聊天"):
        InvocationContext(caller(), DeliveryTarget("chat:gm:other"), "request")


def test_recreated_chat_is_not_the_same_delivery_target():
    with pytest.raises(ValueError, match="内部标识"):
        InvocationContext(caller(), DeliveryTarget("chat:gm:room", "new-instance"), "request")


def test_delegation_scope_matches_all_stable_identifiers():
    invocation(source="delegated", agent="child-1").verify_delegation_scope(
        "chat:gm:room", "room-instance", "child-1"
    )


@pytest.mark.parametrize("sid,session,agent", [
    ("chat:gm:other", "room-instance", "child-1"),
    ("chat:gm:room", "new-instance", "child-1"),
    ("chat:gm:room", "room-instance", "child-2"),
    ("chat:gm:room", None, "child-1"),
])
def test_delegation_rejects_a_changed_or_missing_scope(sid, session, agent):
    with pytest.raises(ValueError):
        invocation(source="delegated", agent="child-1").verify_delegation_scope(
            sid, session, agent
        )


def test_direct_context_cannot_masquerade_as_a_delegation():
    with pytest.raises(ValueError, match="绑定"):
        invocation().verify_delegation_scope("chat:gm:room", "room-instance", "child-1")


def test_delegation_with_no_stored_parent_cannot_be_authorized():
    context = invocation(source="delegated", agent="child-1", session=None)
    with pytest.raises(ValueError, match="原聊天"):
        context.verify_delegation_scope("chat:gm:room", "room-instance", "child-1")


def test_core_can_be_imported_with_the_framework_unavailable():
    script = """
import sys
class RejectFramework:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'core' or fullname.startswith('core.'):
            raise AssertionError('核心模块不能加载框架: ' + fullname)
sys.meta_path.insert(0, RejectFramework())
sys.path.insert(0, sys.argv[1])
from kira_plugin_nai_studio.core.invocation import CallerIdentity
from kira_plugin_nai_studio.core.ports import JobQueue, SessionDirectory
from kira_plugin_nai_studio.core.submission import SubmissionService
from kira_plugin_nai_studio.core.accepted_diagnostics import record_after_accept
assert callable(record_after_accept)
from kira_plugin_nai_studio.core.request_application import apply_request_source
from kira_plugin_nai_studio.core.assets import ImageAsset
from kira_plugin_nai_studio.core.asset_repository import AssetRepository
from kira_plugin_nai_studio.core.asset_service import AssetService
from kira_plugin_nai_studio.core.vibe_cache import make_vibe_cache_key
from kira_plugin_nai_studio.core.recipes import CreationRecipe, RecipeInputs
from kira_plugin_nai_studio.core.recipe_repository import RecipeRepository
from kira_plugin_nai_studio.core.recipe_service import RecipeService
from kira_plugin_nai_studio.core.backup_format import BackupContents, encode_backup_v2, decode_backup
from kira_plugin_nai_studio.core.backup_repository import BackupRepository
from kira_plugin_nai_studio.core.backup_service import BackupService
from kira_plugin_nai_studio.core.gallery_query import GalleryQuery
from kira_plugin_nai_studio.core.gallery_comparison import GalleryComparisonService
from kira_plugin_nai_studio.core.roll_service import RollService, RollSource
assert GalleryQuery('cat').terms == ('cat',)
from kira_plugin_nai_studio.core.fragment_generation import fragment_intent, compose_fragment_batch
assert fragment_intent({'prompt': 'a tree'}).startswith('fragment-intent:') and callable(compose_fragment_batch)
from kira_plugin_nai_studio.core.fragment_image_application import FragmentImageSource, prepare_fragment_images
assert FragmentImageSource and callable(prepare_fragment_images)
from kira_plugin_nai_studio.core.generation_application import GenerationApplication
assert GenerationApplication().compose(requested='nai4c', model='nai4', settings={}, subject='a tree').request.prompt == 'a tree'
from kira_plugin_nai_studio.core.fragment_preparation import FragmentPreparationService, preparation_record
assert FragmentPreparationService and callable(preparation_record)
from kira_plugin_nai_studio.core.fragment_selection import FragmentRule, expand_fragments
from kira_plugin_nai_studio.core.fragment_service import FragmentService, PreparedFragments
from kira_plugin_nai_studio.core.fragment_repository import FragmentRepository
assert FragmentRule and expand_fragments and FragmentService and PreparedFragments and FragmentRepository
from kira_plugin_nai_studio.core.picture_application import PictureApplicationService
assert BackupContents and encode_backup_v2 and decode_backup and BackupRepository and BackupService
assert CreationRecipe and RecipeInputs and RecipeRepository and RecipeService
assert ImageAsset and AssetRepository and AssetService
assert make_vibe_cache_key('alice', b'image', 'nai4', 0.9, protocol='native', base_url='https://relay.example/native', provider_id='first')
assert CallerIdentity('chat', 'alice', 'chat:gm:room').owner
assert JobQueue and SessionDirectory and SubmissionService
assert apply_request_source({'model': 'nai4', 'prompt': 'base'}, {'prompt': 'source'}).request.prompt == 'source'
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(Path(__file__).resolve().parents[2])],
        check=False,
    )
    assert result.returncode == 0
