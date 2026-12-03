"""可注入的服务工厂；事件适配与业务规则分开组装。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .asset_repository import AssetRepository
from .asset_service import AssetService
from .backup_repository import BackupRepository
from .backup_service import BackupService
from .client import ImageClient
from .fragment_preparation import FragmentPreparationService
from .fragment_repository import FragmentRepository
from .fragment_service import FragmentService
from .gallery_comparison import GalleryComparisonService
from .generation_application import GenerationApplication
from .picture_application import PictureApplicationService
from .recipe_repository import RecipeRepository
from .recipe_service import RecipeService
from .repository import Repository
from .roll_service import RollService
from .submission import SubmissionService
from .tag_lookup import TagLookup
from .vibe_cache import VibeEncodingCache
from .worker import Worker


@dataclass(frozen=True)
class Services:
    image_client: Callable[[dict], ImageClient] = ImageClient
    repository: Callable[[Path], Repository] = Repository
    worker: Callable[..., Worker] = Worker
    generation_application: Callable[..., GenerationApplication] = GenerationApplication
    submission: Callable[..., SubmissionService] = SubmissionService
    assets: Callable[..., AssetRepository] = AssetRepository
    asset_service: Callable[..., AssetService] = AssetService
    vibe_cache: Callable[..., VibeEncodingCache] = VibeEncodingCache
    recipes: Callable[..., RecipeRepository] = RecipeRepository
    recipe_service: Callable[..., RecipeService] = RecipeService
    picture_application: Callable[..., PictureApplicationService] = PictureApplicationService
    roll_service: Callable[..., RollService] = RollService
    gallery_comparison: Callable[..., GalleryComparisonService] = GalleryComparisonService
    fragments: Callable[..., FragmentRepository] = FragmentRepository
    fragment_service: Callable[..., FragmentService] = FragmentService
    fragment_preparation: Callable[..., FragmentPreparationService] = FragmentPreparationService
    backup_store: Callable[..., BackupRepository] = BackupRepository
    backup_service: Callable[..., BackupService] = BackupService
    tag_lookup: Callable[..., TagLookup] = TagLookup
