"""Pure non-Qt helper functions for Google Colab Studio."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

from annolid.colab import ColabMetricPoint

_PREFERRED_PLOT_FILENAMES: tuple[str, ...] = (
    "results.png",
    "confusion_matrix_normalized.png",
    "confusion_matrix.png",
    "BoxPR_curve.png",
    "MaskPR_curve.png",
    "val_batch0_pred.jpg",
    "train_batch0.jpg",
)

_VIDEO_SUFFIXES: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})
_IMAGE_SUFFIXES: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
)


def _format_duration(seconds: float) -> str:
    """Format elapsed seconds as ``HH:MM:SS``."""
    total = max(0, int(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def build_metrics_chart_series(
    points: Sequence[ColabMetricPoint],
) -> tuple[
    list[tuple[str, tuple[int, int, int], list[tuple[int, float]]]],
    list[tuple[str, tuple[int, int, int], list[tuple[int, float]]]],
]:
    """Extract loss and mAP50 plotting series from Colab metric points."""
    loss_series: list[tuple[str, tuple[int, int, int], list[tuple[int, float]]]] = []
    train_pts = [
        (p.step, float(p.train_loss)) for p in points if p.train_loss is not None
    ]
    val_pts = [(p.step, float(p.val_loss)) for p in points if p.val_loss is not None]
    if train_pts:
        loss_series.append(("Train Loss", (37, 99, 235), train_pts))
    if val_pts:
        loss_series.append(("Val Loss", (234, 88, 12), val_pts))

    metric_series: list[tuple[str, tuple[int, int, int], list[tuple[int, float]]]] = []
    box_pts = [(p.step, float(p.map50)) for p in points if p.map50 is not None]
    mask_pts = [
        (p.step, float(p.mask_map50)) for p in points if p.mask_map50 is not None
    ]
    if box_pts:
        metric_series.append(("Box mAP50", (22, 163, 74), box_pts))
    if mask_pts:
        metric_series.append(("Mask mAP50", (13, 148, 136), mask_pts))

    return loss_series, metric_series


def collect_monitor_plot_paths(output_dir: Path) -> list[Path]:
    """Discover and rank generated training plot images under ``output_dir``."""
    if not output_dir.is_dir():
        return []
    imgs = [
        p
        for p in output_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ]
    imgs.sort(
        key=lambda p: (
            _PREFERRED_PLOT_FILENAMES.index(p.name)
            if p.name in _PREFERRED_PLOT_FILENAMES
            else (
                len(_PREFERRED_PLOT_FILENAMES)
                if "mosaic" in p.name.lower() or "preview" in p.name.lower()
                else len(_PREFERRED_PLOT_FILENAMES) + 1
            ),
            p.name,
        )
    )
    return imgs


def resolve_colab_open_target(output_dir: Path) -> Optional[Path]:
    """Resolve the best artifact (predictions folder, rendered video, or LabelMe folder) to open in Annolid."""
    root = Path(output_dir)
    if not root.exists():
        return None
    if root.is_file():
        return root

    preds_dir = root / "predictions"
    if preds_dir.is_dir():
        return preds_dir

    videos = [
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in _VIDEO_SUFFIXES
    ]
    if videos:

        def _video_rank(p: Path) -> tuple[int, int, str]:
            low = p.name.lower()
            if "full" in low or "annotated" in low or "tracked" in low:
                tier = 0
            elif "before_vs_after" in low or "comparison" in low:
                tier = 1
            else:
                tier = 2
            try:
                neg_size = -int(p.stat().st_size)
            except OSError:
                neg_size = 0
            return (tier, neg_size, p.name)

        videos.sort(key=_video_rank)
        return videos[0]

    for sub in sorted(root.iterdir()):
        if sub.is_dir() and any(
            f.is_file()
            and (f.suffix.lower() in _IMAGE_SUFFIXES or f.suffix.lower() == ".json")
            for f in sub.iterdir()
        ):
            return sub

    return root


def find_best_checkpoint(downloaded_files: Sequence[str]) -> Optional[str]:
    """Return the highest-priority trained checkpoint path from downloaded files."""
    candidates = [Path(p) for p in list(downloaded_files or ()) if str(p).strip()]
    preferred_names = ("best.pt", "best.onnx", "model_final.pth", "best.pth", "last.pt")
    for target_name in preferred_names:
        for cand in candidates:
            if cand.name.lower() == target_name:
                return str(cand)
    for cand in candidates:
        if cand.suffix.lower() in {".pt", ".pth", ".ckpt", ".onnx"}:
            return str(cand)
    return None


def resolve_backend_for_sign_in_method(choice: str, *, has_colab_cli: bool) -> str:
    """Map a Colab sign-in dialog choice to the target execution backend."""
    return {
        "personal": "cli",
        "colab-cli": "cli",
        "oauth2": "api",
        "adc": "cli" if has_colab_cli else "api",
        "drive": "notebook",
    }.get(str(choice or "").strip().lower(), "auto")


def format_account_banner_fields(info: dict[str, Any]) -> dict[str, str]:
    """Normalize account-info payload into banner/tab display strings."""
    data = dict(info or {})
    signed_in = bool(data.get("signed_in"))
    email = str(data.get("email") or "").strip()
    provider = str(data.get("provider") or "").strip()
    balance = str(data.get("compute_balance") or "").strip()
    rate = str(data.get("usage_rate") or "").strip()
    expires = str(data.get("expires_in") or "").strip()
    active = data.get("active_assignments")

    if signed_in:
        who = email or "Connected Google Account"
        usage_bits = [b for b in (balance, rate) if b]
        if active is not None:
            usage_bits.append(f"{active} active")
        return {
            "signed_in": "1",
            "dot_style": "color: #16a34a;",
            "who": who,
            "usage": " · ".join(usage_bits) if usage_bits else (provider or ""),
            "provider": provider or "—",
            "balance": " · ".join(b for b in (balance, rate) if b) or "—",
            "expiry": f"Expires in {expires}" if expires else "Active",
        }
    return {
        "signed_in": "",
        "dot_style": "color: #d97706;",
        "who": "",
        "usage": "",
        "provider": provider or "—",
        "balance": "—",
        "expiry": "—",
    }


def format_friendly_colab_error(raw_message: str) -> str:
    """Turn technical Colab/Drive errors into plain-English guidance + technical detail."""
    msg = str(raw_message or "").strip()
    low = msg.lower()
    tip = ""
    if "invalid_grant" in low:
        tip = (
            "Your Google sign-in code or session expired.\n"
            "Click 'Sign In with Google', approve access in the newest browser tab, "
            "and paste the code right away."
        )
    elif "allocation refused" in low or "too many active sessions" in low:
        tip = (
            "Your Google Colab account has reached its active GPU limit.\n"
            "Open the Account & Runtimes tab, stop an idle runtime (or reuse it via Advanced Options), and try again."
        )
    elif "quota project" in low:
        tip = (
            "Google Cloud ADC needs a quota project for the REST API.\n"
            "For personal Gmail accounts (no Google Cloud needed), click 'Sign In with Google' "
            "and keep Execution Mode on 'Auto (Recommended)'."
        )
    elif "google drive folder not found" in low:
        tip = (
            "That Google Drive folder was not found.\n"
            "Make sure the Colab notebook finished saving outputs to Drive and check the folder name."
        )
    elif "credentials file not found" in low or "google_oauth_credentials.json" in low:
        tip = (
            "Local Drive API sync requires a Desktop OAuth client JSON file.\n"
            "Tip: You don't need Google Cloud at all if you sign in with your personal Gmail account "
            "and enable 'Save to Google Drive' (mounts Drive directly inside Colab)."
        )
    elif "cancelled" in low:
        tip = "The Colab task was cancelled."
    if tip:
        return f"{tip}\n\nDetails:\n{msg}"
    return msg


__all__ = [
    "_format_duration",
    "build_metrics_chart_series",
    "collect_monitor_plot_paths",
    "find_best_checkpoint",
    "format_account_banner_fields",
    "format_friendly_colab_error",
    "resolve_backend_for_sign_in_method",
    "resolve_colab_open_target",
]
