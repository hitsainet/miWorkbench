"""
HuggingFace SAE service layer.

This module contains business logic for downloading and uploading SAEs
from/to HuggingFace Hub. It handles repository preview, file download
with progress tracking, and upload operations.
"""

import json
import logging
import os
import re
from typing import Optional, List, Dict, Any, Callable, NamedTuple
from pathlib import Path
import asyncio
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import HfApi, hf_hub_download, snapshot_download, list_repo_files
from huggingface_hub.utils import RepositoryNotFoundError, EntryNotFoundError

from ..core.config import settings
from ..schemas.sae import HFFileInfo, HFRepoPreviewResponse

logger = logging.getLogger(__name__)


def hub_token(policy: str, explicit: Optional[str] = None):
    """`core.hub_auth.hub_token`, imported late (that module imports `resolve_hf_token` from here)."""
    from ..core.hub_auth import hub_token as _hub_token

    return _hub_token(policy, explicit)

# Thread pool for running blocking HF operations
_executor = ThreadPoolExecutor(max_workers=2)


#: The reason `resolve_hf_token_detail` gives when the saved token exists but could not be read (the database was
#: unreachable, or the row did not decrypt): a stable code for the log line and the operator's error (ENH-011 N4).
HF_TOKEN_UNREADABLE = "hf_token_unreadable"


class TokenResolution(NamedTuple):
    """A resolved token and, when the saved one could not be read, why (`HF_TOKEN_UNREADABLE`); else None."""

    token: Any
    reason: Optional[str] = None


def resolve_hf_token(explicit: Optional[str] = None) -> Optional[str]:
    """`resolve_hf_token_detail(explicit).token`: the signature every existing caller uses."""
    return resolve_hf_token_detail(explicit).token


def resolve_hf_token_detail(explicit: Optional[str] = None) -> TokenResolution:
    """A HuggingFace token from the request, the environment, or the DB, with the reason it is missing when the DB
    tier could not be read.

    AN UNREADABLE SAVED TOKEN IS ONE WARNING, NOT A DEBUG LINE (ENH-011 WB-1, N4). It used to log at DEBUG and return
    None, so an operator's gated download ran anonymously and the Hub's 401 read as "the repository is gated". Now it
    logs `hf_token_unreadable` once at WARNING with the exception's TYPE only (its text, or a traceback, can hold the
    value), and the reason travels out so the download's failure can say the saved token could not be read.

    ONE COPY. This block was written out twice in this file, and a third caller
    (the J-lens acquisition path) would have made it three — at which point the
    three would start to differ, and the one that forgets the
    `.lower() == "none"` guard passes the literal string "none" to `HfApi` and
    gets a 401 that reads like a bad token rather than a missing one.

    Precedence is deliberate: an explicit token belongs to THIS request, the
    environment belongs to the deployment, and the encrypted setting belongs to
    the installation. Later tiers are fallbacks, never overrides.

    Returns None rather than an empty string, because `HfApi(token="")` is a malformed
    credential. ⚠ `None` is NOT anonymous (045 FR-18, A28): in huggingface_hub 2.x
    `token=None` means "use `HF_TOKEN` or the cached token". Only `token=False` is anonymous;
    agents get it from `core.hub_auth.hub_token`, which never calls this function for them.

    ⚠ THE PRECEDENCE ABOVE USED TO BE A LIE FOR ONE CLASS OF INPUT. This was
    `explicit or settings.hf_token`, and `"   "` and `"none"` are both TRUTHY —
    so a present-but-empty explicit token suppressed the environment tier
    entirely and fell through only to the database. A UI that sends the string
    "none" for a cleared optional field therefore disabled a perfectly good
    `HF_TOKEN` env var, and the resulting 401 read like a bad credential rather
    than a skipped one. Every tier is now normalised before it is chosen
    between, so "absent" means the same thing at each.
    """

    def _clean(value: Optional[str]) -> Optional[str]:
        if not value:
            return None
        stripped = value.strip()
        if not stripped or stripped.lower() == "none":
            return None
        return stripped

    token = _clean(explicit) or _clean(settings.hf_token)
    reason = None
    if token is None:
        try:
            from ..core.database import SyncSessionLocal
            from ..core.encryption import decrypt_value
            from ..models.app_setting import AppSetting

            with SyncSessionLocal() as db_session:
                db_setting = (
                    db_session.query(AppSetting)
                    .filter(AppSetting.key == "hf_token")
                    .first()
                )
                if db_setting:
                    token = _clean(
                        decrypt_value(db_setting.value, setting_key="hf_token")
                        if db_setting.is_sensitive
                        else db_setting.value
                    )
        except Exception as exc:  # noqa: BLE001 - an unreachable DB means no saved token, said once and plainly
            reason = HF_TOKEN_UNREADABLE
            logger.warning(
                "%s: the saved Hugging Face token could not be read (%s); this Hub call goes without it",
                HF_TOKEN_UNREADABLE, type(exc).__name__,
            )
    return TokenResolution(token, reason)


class HuggingFaceSAEService:
    """Service class for HuggingFace SAE operations."""

    # Common SAE file patterns
    SAE_FILE_PATTERNS = [
        "*.safetensors",
        "sae_weights.pt",
        "sae_weights.safetensors",
        "cfg.json",
        "config.json",
        "sparsity_*.json",
        "params.npz",  # Gemma Scope format
    ]

    # Known SAE repository patterns (model name hints)
    MODEL_NAME_PATTERNS = {
        "gemma-scope": "gemma",
        "gpt2": "gpt2",
        "llama": "llama",
        "mistral": "mistral",
        "pythia": "pythia",
    }

    @staticmethod
    async def preview_repository(
        repo_id: str,
        access_token: Optional[str] = None,
        hub_auth: str = "anonymous",
    ) -> HFRepoPreviewResponse:
        """
        Preview a HuggingFace repository to discover available SAEs.

        Args:
            repo_id: HuggingFace repository ID (e.g., "google/gemma-scope-2b-pt-res")
            access_token: Optional access token for private repos
            hub_auth: 045 FR-18 — "stored" resolves today's token; anything else (an agent; the
                fail-closed default) previews anonymously with `token=False`.

        Returns:
            Repository preview with file list and detected SAE paths
        """
        token = hub_token(hub_auth, access_token)

        def _preview() -> HFRepoPreviewResponse:
            api = HfApi(token=token)

            try:
                # Get repository info
                repo_info = api.repo_info(repo_id=repo_id, repo_type="model")
            except RepositoryNotFoundError:
                # Try as dataset
                try:
                    repo_info = api.repo_info(repo_id=repo_id, repo_type="dataset")
                except RepositoryNotFoundError:
                    raise ValueError(f"Repository not found: {repo_id}")

            # List all files
            try:
                files = list_repo_files(repo_id=repo_id, token=token)
            except Exception as e:
                logger.warning(f"Error listing files: {e}")
                files = []

            # Analyze files
            file_infos: List[HFFileInfo] = []
            sae_paths: List[str] = []
            total_size = 0

            for file_path in files:
                # Check if this looks like an SAE file
                is_sae = HuggingFaceSAEService._is_sae_file(file_path)

                # Extract layer number from filepath (e.g., "layer_1/..." -> 1)
                layer_match = re.search(r'layer[_/](\d+)', file_path, re.IGNORECASE)
                layer_num = int(layer_match.group(1)) if layer_match else None

                file_info = HFFileInfo(
                    filepath=file_path,
                    size_bytes=None,  # Would need additional API call per file
                    is_sae=is_sae,
                    layer=layer_num
                )
                file_infos.append(file_info)

                # Track SAE directories/files
                if is_sae:
                    # Get parent directory for grouped SAEs
                    parent = str(Path(file_path).parent)
                    if parent and parent != "." and parent not in sae_paths:
                        sae_paths.append(parent)

            # Published layouts (dictionary_learning trainer dirs, Goodfire .pth): read what their own
            # files say and mark every file of the SAE (ml/published_sae_formats.py).
            HuggingFaceSAEService._mark_published(repo_id, files, file_infos, sae_paths, token)

            # Detect model name from repo
            model_name = HuggingFaceSAEService._detect_model_name(repo_id)

            # Filter SAE files for the sae_files list and sort by layer, then L0 value
            sae_files = [f for f in file_infos if f.is_sae]
            sae_files.sort(key=lambda f: HuggingFaceSAEService._extract_sort_key(f.filepath))

            # Sort SAE paths by layer number and L0 as well
            sae_paths.sort(key=HuggingFaceSAEService._extract_sort_key)

            return HFRepoPreviewResponse(
                repo_id=repo_id,
                repo_type="model",
                description=None,  # Would need additional API call
                files=file_infos,
                sae_files=sae_files,
                sae_paths=sae_paths if sae_paths else ["."],
                model_name=model_name,
                total_size_bytes=total_size if total_size > 0 else None
            )

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(_executor, _preview)

    #: At most this many dictionary_learning config.json files are read in one preview.
    PUBLISHED_CONFIG_LIMIT = 256

    @staticmethod
    def _fetch_json(repo_id: str, filename: str, token: Any) -> Dict[str, Any]:
        with open(hf_hub_download(repo_id=repo_id, filename=filename, token=token), "r") as f:
            return json.load(f)

    @staticmethod
    async def inspect_published(repo_id: str, filepath: str, revision: Optional[str] = None,
                                hub_auth: str = "anonymous", access_token: Optional[str] = None):
        """The published-format info of the SAE a download names, or None when it is not one.

        A Goodfire file is known by its name; a dictionary_learning trainer directory by its
        ``config.json`` (read here, before anything large is downloaded).
        """
        from ..ml import published_sae_formats as published

        info = published.goodfire_info(repo_id, filepath)
        if info is not None:
            return info
        # Only a dictionary_learning trainer directory (its own ``trainer_<N>`` naming) is read here;
        # any other path goes straight to the download, whose task runs the same checks after it.
        if not published.DL_TRAINER_DIR.match(Path(filepath.rstrip("/")).name):
            return None
        token = hub_token(hub_auth, access_token)

        def _read():
            try:
                with open(hf_hub_download(repo_id=repo_id, filename=f"{filepath.rstrip('/')}/{published.DL_CONFIG}",
                                          revision=revision, token=token), "r") as f:
                    return published.dictionary_learning_info(json.load(f))
            except Exception:  # no config.json there, or unreadable: not this format (the task re-checks)
                return None

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(_executor, _read)

    @staticmethod
    def _mark_published(repo_id: str, files: List[str], file_infos: List[HFFileInfo],
                        sae_paths: List[str], token: Any) -> None:
        from ..ml import published_sae_formats as published

        present = set(files)
        infos: Dict[str, Any] = {}  # directory (dictionary_learning) or file (Goodfire) -> info
        dl_dirs = sorted({
            str(Path(f).parent) for f in files
            if Path(f).name == published.DL_WEIGHTS and str(Path(f).parent / published.DL_CONFIG) in present
        })[: HuggingFaceSAEService.PUBLISHED_CONFIG_LIMIT]

        def _read(directory: str):
            try:
                cfg = HuggingFaceSAEService._fetch_json(repo_id, f"{directory}/{published.DL_CONFIG}", token)
            except Exception as e:  # one unreadable config must not sink the preview
                logger.warning(f"Could not read {repo_id}/{directory}/config.json: {e}")
                return directory, None
            return directory, published.dictionary_learning_info(cfg)

        if dl_dirs:
            from concurrent.futures import ThreadPoolExecutor as _Pool

            with _Pool(max_workers=8) as pool:
                for directory, info in pool.map(_read, dl_dirs):
                    if info is not None:
                        infos[directory] = info
        for f in files:
            info = published.goodfire_info(repo_id, f)
            if info is not None:
                infos[f] = info

        for fi in file_infos:
            parent = str(Path(fi.filepath).parent)
            info = infos.get(fi.filepath)
            if info is None and Path(fi.filepath).name in (published.DL_WEIGHTS, published.DL_CONFIG):
                info = infos.get(parent)
            if info is None:
                continue
            fi.is_sae = True
            fi.layer = info.layer
            fi.sae_format = info.sae_format
            fi.architecture = info.architecture
            fi.n_features = info.d_sae
            fi.d_in = info.d_in
            fi.k = info.k
            fi.model_name = info.lm_name
            fi.hook_point = info.hook_point
            fi.import_blocker = info.blocker
            if parent and parent != "." and parent not in sae_paths:
                sae_paths.append(parent)

    @staticmethod
    def _extract_sort_key(path: str) -> tuple[int, int, int]:
        """Extract layer, dimension, and L0 value from a path for natural sorting.

        Handles paths like:
        - layer_1/width_65k/average_l0_71/...
        - layer_10/width_16k/average_l0_139/...
        - gemma-scope-2b-pt-res/layer_5/width_16k/average_l0_82/...

        Returns a tuple (layer_number, dimension, l0_value) for sorting.
        Uses 999999 as default for missing values to put them at the end.
        """
        # Extract layer number
        layer_match = re.search(r'layer[_/](\d+)', path, re.IGNORECASE)
        layer_num = int(layer_match.group(1)) if layer_match else 999999

        # Extract dimension/width (e.g., width_16k -> 16000, width_65k -> 65000)
        width_match = re.search(r'width[_/](\d+)k', path, re.IGNORECASE)
        dimension = int(width_match.group(1)) * 1000 if width_match else 999999

        # Extract L0 value (e.g., average_l0_139, canonical_l0_71)
        l0_match = re.search(r'_l0[_/](\d+)', path, re.IGNORECASE)
        l0_value = int(l0_match.group(1)) if l0_match else 999999

        return (layer_num, dimension, l0_value)

    @staticmethod
    def _is_sae_file(file_path: str) -> bool:
        """Check if a file path looks like an SAE file."""
        path = Path(file_path)
        name = path.name.lower()

        # Check for Gemma Scope params.npz format
        if name == "params.npz":
            return True

        # Check for SAE-specific files
        sae_indicators = [
            "sae_weights",
            "cfg.json",
            "sparsity",
            "decoder",
            "encoder",
            "W_enc",
            "W_dec",
            "b_enc",
            "b_dec",
        ]

        for indicator in sae_indicators:
            if indicator.lower() in name:
                return True

        # Check for safetensors in SAE-looking directories
        if path.suffix == ".safetensors":
            parent = str(path.parent).lower()
            if any(x in parent for x in ["layer", "width", "canonical", "res", "mlp", "attn"]):
                return True

        # Check for npz files in Gemma Scope style directories
        if path.suffix == ".npz":
            parent = str(path.parent).lower()
            if any(x in parent for x in ["layer", "width", "average_l0"]):
                return True

        return False

    @staticmethod
    def _detect_model_name(repo_id: str) -> Optional[str]:
        """Try to detect the target model name from repo ID."""
        repo_lower = repo_id.lower()

        for pattern, model_name in HuggingFaceSAEService.MODEL_NAME_PATTERNS.items():
            if pattern in repo_lower:
                return model_name

        return None

    @staticmethod
    async def download_sae(
        repo_id: str,
        filepath: str,
        local_dir: Path,
        revision: Optional[str] = None,
        access_token: Optional[str] = None,
        progress_callback: Optional[Callable[[float, int, int], None]] = None,
        hub_auth: str = "anonymous",
    ) -> Dict[str, Any]:
        """
        Download SAE files from HuggingFace.

        Args:
            repo_id: HuggingFace repository ID
            filepath: Path within repository (can be file or directory)
            local_dir: Local directory to download to
            revision: Git revision/branch (defaults to main)
            access_token: Optional access token
            progress_callback: Optional callback(progress_percent, bytes_downloaded, total_bytes)

        Returns:
            Dict with download info including local_path, file_size, metadata
        """
        token = hub_token(hub_auth, access_token)  # 045 FR-18: False (anonymous) unless "stored"
        local_dir.mkdir(parents=True, exist_ok=True)

        def _download() -> Dict[str, Any]:
            try:
                # Try to determine if filepath is a directory or file
                files = list_repo_files(repo_id=repo_id, token=token, revision=revision)
                # A directory matches its own files only: "trainer_1" must not take "trainer_10/...".
                prefix = filepath.rstrip("/")
                matching_files = [f for f in files if f == prefix or f.startswith(prefix + "/")]

                if len(matching_files) == 0:
                    raise EntryNotFoundError(f"Path not found: {filepath}")

                elif len(matching_files) == 1 and matching_files[0] == filepath:
                    # Single file download
                    local_path = hf_hub_download(
                        repo_id=repo_id,
                        filename=filepath,
                        local_dir=str(local_dir),
                        revision=revision,
                        token=token,
                        local_dir_use_symlinks=False
                    )
                    file_size = os.path.getsize(local_path)

                    return {
                        "local_path": local_path,
                        "file_size_bytes": file_size,
                        "files_downloaded": [filepath],
                        "is_directory": False
                    }

                else:
                    # Directory download (multiple files)
                    # Filter to files within the requested path
                    allow_patterns = [f"{prefix}/*"] if not filepath.endswith("*") else [filepath]

                    local_path = snapshot_download(
                        repo_id=repo_id,
                        local_dir=str(local_dir),
                        revision=revision,
                        token=token,
                        allow_patterns=allow_patterns,
                        local_dir_use_symlinks=False
                    )

                    # Calculate total size
                    total_size = 0
                    downloaded_files = []
                    for f in matching_files:
                        file_path = local_dir / f
                        if file_path.exists():
                            total_size += file_path.stat().st_size
                            downloaded_files.append(f)

                    return {
                        "local_path": str(local_dir / filepath),
                        "file_size_bytes": total_size,
                        "files_downloaded": downloaded_files,
                        "is_directory": True
                    }

            except EntryNotFoundError:
                raise ValueError(f"Path not found in repository: {filepath}")
            except RepositoryNotFoundError:
                raise ValueError(f"Repository not found: {repo_id}")
            except Exception as e:
                logger.error(f"Error downloading SAE: {e}")
                raise

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(_executor, _download)

    @staticmethod
    async def upload_sae(
        local_path: Path,
        repo_id: str,
        filepath: str,
        access_token: str,
        create_repo: bool = False,
        private: bool = False,
        commit_message: str = "Upload SAE"
    ) -> Dict[str, Any]:
        """
        Upload SAE files to HuggingFace.

        Args:
            local_path: Local path to SAE files
            repo_id: Target HuggingFace repository ID
            filepath: Target path within repository
            access_token: HuggingFace token with write permissions, or None to use the
                stored/environment one
            create_repo: Create repository if it doesn't exist
            private: Make repository private (only if creating)
            commit_message: Commit message for the upload

        Returns:
            Dict with upload info including url and commit_hash

        ⚠ THIS WAS THE ONE PATH IN THIS FILE THAT DID NOT RESOLVE ITS TOKEN. The preview and
        download paths both call `resolve_hf_token`; the upload took a REQUIRED `access_token`
        straight to `HfApi`, so a write token stored in Settings → API Keys could not be used and
        the operator had to paste one into every request. Worse, the probe-definition publish
        endpoint's docstring asserted "the same resolver the SAE upload uses" — a claim about a
        neighbouring path that was simply untrue, and the kind of statement nothing tests.
        `test_hf_sae_upload_resolves_its_token.py` now pins the resolution and the refusal.
        """
        token = resolve_hf_token(access_token)
        if not token:
            raise ValueError(
                "no HuggingFace token with write permissions: pass one in the request, set "
                "HF_TOKEN, or store one in Settings → API Keys. Refused before the upload starts, "
                "because an anonymous HfApi fails at the commit with a 401 that reads like a bad "
                "credential rather than a missing one"
            )

        def _upload() -> Dict[str, Any]:
            api = HfApi(token=token)

            # Create repo if requested
            if create_repo:
                api.create_repo(
                    repo_id=repo_id,
                    repo_type="model",
                    private=private,
                    exist_ok=True
                )
                logger.info(f"Repository ensured: {repo_id}")

            # Upload files
            if local_path.is_dir():
                # Upload directory
                commit = api.upload_folder(
                    folder_path=str(local_path),
                    repo_id=repo_id,
                    path_in_repo=filepath,
                    commit_message=commit_message
                )
            else:
                # Upload single file
                commit = api.upload_file(
                    path_or_fileobj=str(local_path),
                    path_in_repo=f"{filepath}/{local_path.name}" if filepath else local_path.name,
                    repo_id=repo_id,
                    commit_message=commit_message
                )

            # Get the URL
            url = f"https://huggingface.co/{repo_id}/tree/main/{filepath}"

            # ⚠ `commit_hash` was hardcoded None beside a comment saying it "would need to get
            # from API response" — and the response was already in hand and discarded. A response
            # field that is always None is worse than an absent one: `SAEUploadResponse` declares
            # it, so a caller reads "this upload has no commit" rather than "nobody looked".
            return {
                "repo_id": repo_id,
                "filepath": filepath,
                "url": url,
                "commit_hash": getattr(commit, "oid", None),
            }

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(_executor, _upload)

    @staticmethod
    async def check_token_permissions(access_token: str) -> Dict[str, bool]:
        """
        Check what permissions an access token has.

        Args:
            access_token: HuggingFace access token to check

        Returns:
            Dict with permission flags (read, write, etc.)
        """
        def _check() -> Dict[str, bool]:
            api = HfApi(token=access_token)

            try:
                # Get user info - if this works, token is valid
                whoami = api.whoami()
                return {
                    "valid": True,
                    "username": whoami.get("name", "unknown"),
                    "read": True,
                    "write": True  # Assume write if token is valid (can't easily check)
                }
            except Exception as e:
                logger.warning(f"Token validation failed: {e}")
                return {
                    "valid": False,
                    "username": None,
                    "read": False,
                    "write": False
                }

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(_executor, _check)

    @staticmethod
    def get_sae_storage_path(sae_id: str) -> Path:
        """
        Get the local storage path for an SAE.

        Args:
            sae_id: SAE identifier

        Returns:
            Path to SAE storage directory
        """
        return settings.data_dir / "saes" / sae_id

    @staticmethod
    def ensure_sae_storage_dir() -> Path:
        """
        Ensure the SAE storage directory exists.

        Returns:
            Path to SAE storage directory
        """
        sae_dir = settings.data_dir / "saes"
        sae_dir.mkdir(parents=True, exist_ok=True)
        return sae_dir
