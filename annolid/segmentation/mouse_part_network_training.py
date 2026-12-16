"""Synthetic 3D atlas dataset generation, training, and few-shot fine-tuning
for :class:`annolid.segmentation.mouse_part_network.MousePartMorphNet`.

All ``torch`` imports are deferred until execution so lean Annolid installs
without PyTorch remain completely unaffected.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import math
from pathlib import Path
import threading
import time
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

import cv2
import numpy as np

from annolid.segmentation.ants_registration import (
    ANTsMouseAtlasRegistrar,
    ANTsRegistrationConfig,
    _build_square_mapping,
    _crop_mask_to_square_area_preserving,
    _crop_to_square,
)
from annolid.segmentation.body_parts_pose import estimate_body_frame_pose
from annolid.segmentation.mouse_3d_atlas import Mouse3DAtlas

if TYPE_CHECKING:
    from annolid.segmentation.mouse_part_network import (
        MorphNetTrainConfig,
        MorphNetTrainingReport,
        MousePartMorphNetConfig,
    )

# ---------------------------------------------------------------------------
# Synthetic 3D Atlas + Cutie Mask Adaptation Dataset & Training Loop
# ---------------------------------------------------------------------------


def _augment_cutie_mask_edges(
    mask: np.ndarray,
    part_map: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply realistic Cutie-style boundary roughness / slight morphological jitter."""
    m_u8 = mask.astype(np.uint8)
    op = float(rng.random())
    if op < 0.25:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        m_u8 = cv2.dilate(m_u8, k, iterations=1)
    elif op < 0.45:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        eroded = cv2.erode(m_u8, k, iterations=1)
        if int(np.count_nonzero(eroded)) >= 20:
            m_u8 = eroded
    new_mask = m_u8 > 0
    new_parts = part_map.copy()
    new_parts[~new_mask] = 0
    added = new_mask & (new_parts == 0)
    if np.any(added) and np.any(new_parts > 0):
        inv = (new_parts == 0).astype(np.uint8)
        _d, nearest = cv2.distanceTransformWithLabels(
            inv, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
        )
        ys, xs = np.nonzero(inv == 0)
        if ys.size > 0:
            idx_m = np.clip(nearest[added] - 1, 0, ys.size - 1)
            new_parts[added] = new_parts[ys[idx_m], xs[idx_m]]
    return new_mask, new_parts


def _prepare_training_sample(
    mask_sq: np.ndarray,
    part_map_sq: np.ndarray,
    rgb_sq: Optional[np.ndarray],
    cfg: MousePartMorphNetConfig,
    rng: np.random.Generator,
    *,
    is_train: bool = True,
    rgb_dropout_prob: float = 0.40,
    true_yaw_deg: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tight-crop normalize, canonically orient (+x anterior), and assemble input tensor."""
    from annolid.segmentation.mouse_part_network import (
        _rotate_square_array,
        build_morph_input_tensor,
    )

    S = int(cfg.input_size)
    raw_m = np.asarray(mask_sq, dtype=bool)
    raw_p = np.asarray(part_map_sq, dtype=np.uint8)

    # Match inference framing 1:1 via area-preserving tight isotropic square crop mapping!
    mapping = _build_square_mapping(raw_m, square_size=S, pad_ratio=0.24)
    m = _crop_mask_to_square_area_preserving(raw_m, mapping, threshold=0.15)
    p = _crop_to_square(
        raw_p,
        mapping,
        interpolation=cv2.INTER_NEAREST,
        border_value=0.0,
    ).astype(np.uint8)
    # Propagate part IDs onto any thin-tail pixels preserved by area-preserving downsampling
    p[~m] = 0
    added_p = m & (p == 0)
    if np.any(added_p) and np.any(p > 0):
        inv_p = (p == 0).astype(np.uint8)
        _d, near_p = cv2.distanceTransformWithLabels(
            inv_p, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
        )
        pys, pxs = np.nonzero(inv_p == 0)
        if pys.size > 0:
            idx_p = np.clip(near_p[added_p] - 1, 0, pys.size - 1)
            p[added_p] = p[pys[idx_p], pxs[idx_p]]
    rgb = (
        _crop_to_square(
            rgb_sq,
            mapping,
            interpolation=cv2.INTER_LINEAR,
            border_value=0,
        ).astype(np.uint8)
        if rgb_sq is not None
        else None
    )

    if cfg.canonical_align and np.any(m):
        if true_yaw_deg is not None:
            base_yaw = float(true_yaw_deg)
        else:
            pose = estimate_body_frame_pose(m)
            base_yaw = math.degrees(math.atan2(pose.axial_vec[1], pose.axial_vec[0]))
        jitter = float(rng.uniform(-28.0, 28.0)) if is_train else 0.0
        rot_deg = base_yaw + jitter
        m = (
            _rotate_square_array(
                m.astype(np.float32),
                rot_deg,
                interpolation=cv2.INTER_LINEAR,
                border_value=0.0,
            )
            > 0.35
        )
        p = _rotate_square_array(
            p,
            rot_deg,
            interpolation=cv2.INTER_NEAREST,
            border_value=0,
        )
        p[~m] = 0
        added_r = m & (p == 0)
        if np.any(added_r) and np.any(p > 0):
            inv_r = (p == 0).astype(np.uint8)
            _d, near_r = cv2.distanceTransformWithLabels(
                inv_r, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
            )
            rys, rxs = np.nonzero(inv_r == 0)
            if rys.size > 0:
                idx_r = np.clip(near_r[added_r] - 1, 0, rys.size - 1)
                p[added_r] = p[rys[idx_r], rxs[idx_r]]
        if rgb is not None:
            rgb = _rotate_square_array(
                rgb,
                rot_deg,
                interpolation=cv2.INTER_LINEAR,
                border_value=(0, 0, 0),
            )

    if is_train:
        m, p = _augment_cutie_mask_edges(m, p, rng)
        if cfg.use_rgb and float(rng.random()) < float(rgb_dropout_prob):
            rgb = None

    x_feat = build_morph_input_tensor(m, square_rgb=rgb, use_rgb=cfg.use_rgb)
    return x_feat, p.astype(np.int64), m.astype(np.float32)


def generate_synthetic_morph_dataset(
    cfg: MousePartMorphNetConfig,
    *,
    num_train_samples: int = 256,
    num_val_samples: int = 48,
    rgb_dropout_prob: float = 0.40,
    include_tail_prob: float = 0.68,
    seed: int = 42,
) -> Dict[str, Any]:
    """Pre-generate deterministic synthetic 3D Mouse Atlas train/val tensors for shared ablations."""
    rng_train = np.random.default_rng(int(seed))
    rng_val = np.random.default_rng(int(seed) + 9973)
    atlas = Mouse3DAtlas()
    S = int(cfg.input_size)

    train_x: List[np.ndarray] = []
    train_y: List[np.ndarray] = []
    train_m: List[np.ndarray] = []
    for _ in range(int(num_train_samples)):
        rendered, syn_rgb = atlas.sample_random_training_example(
            rng_train,
            image_size=(S, S),
            granularity=cfg.granularity,
            camera_view=cfg.camera_view,
            include_tail_prob=include_tail_prob,
        )
        xf, yf, mf = _prepare_training_sample(
            rendered.binary_mask,
            rendered.part_map,
            syn_rgb,
            cfg,
            rng_train,
            is_train=True,
            rgb_dropout_prob=rgb_dropout_prob,
            true_yaw_deg=rendered.pose.yaw_deg,
        )
        train_x.append(xf)
        train_y.append(yf)
        train_m.append(mf)

    val_x: List[np.ndarray] = []
    val_y: List[np.ndarray] = []
    val_m: List[np.ndarray] = []
    for _ in range(int(num_val_samples)):
        rendered, syn_rgb = atlas.sample_random_training_example(
            rng_val,
            image_size=(S, S),
            granularity=cfg.granularity,
            camera_view=cfg.camera_view,
            include_tail_prob=include_tail_prob,
        )
        xf, yf, mf = _prepare_training_sample(
            rendered.binary_mask,
            rendered.part_map,
            syn_rgb,
            cfg,
            rng_val,
            is_train=False,
            rgb_dropout_prob=0.0,
            true_yaw_deg=rendered.pose.yaw_deg,
        )
        val_x.append(xf)
        val_y.append(yf)
        val_m.append(mf)

    return {
        "train_x": train_x,
        "train_y": train_y,
        "train_m": train_m,
        "val_x": val_x,
        "val_y": val_y,
        "val_m": val_m,
    }


def _resolve_svf_loss_weights(
    head_mode: str,
    *,
    silhouette_loss_weight: float,
    smoothness_loss_weight: float,
    jacobian_loss_weight: float,
) -> Tuple[float, float, float]:
    """Return ``(silhouette_w, smoothness_w, jacobian_w)`` honoring ``head_mode``."""
    no_svf = head_mode == "direct_no_svf"
    sil_w = 0.0 if no_svf else float(silhouette_loss_weight)
    sm_w = 0.0 if no_svf else float(smoothness_loss_weight)
    jac_w = (
        0.0
        if head_mode in {"direct_only", "direct_no_svf"}
        else float(jacobian_loss_weight)
    )
    return sil_w, sm_w, jac_w


def _effective_svf_loss_weights(
    cfg: MousePartMorphNetConfig,
    train_config: MorphNetTrainConfig,
) -> Tuple[float, float, float]:
    """Return ``(silhouette_w, smoothness_w, jacobian_w)`` honoring ``cfg.head_mode``."""
    return _resolve_svf_loss_weights(
        cfg.head_mode,
        silhouette_loss_weight=train_config.silhouette_loss_weight,
        smoothness_loss_weight=train_config.smoothness_loss_weight,
        jacobian_loss_weight=train_config.jacobian_loss_weight,
    )


def _build_morph_net_base_dataset(
    train_config: MorphNetTrainConfig,
    atlas: Mouse3DAtlas,
    rng_train: np.random.Generator,
    rng_val: np.random.Generator,
    *,
    log_fn: Callable[[str], None],
    prog_fn: Callable[[int, str], None],
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[
    List[np.ndarray],
    List[np.ndarray],
    List[np.ndarray],
    List[bool],
    List[float],
    List[np.ndarray],
    List[np.ndarray],
    List[np.ndarray],
]:
    """Assemble synthetic + optional extra labeled train/val crops for MorphNet."""
    cfg = train_config.model_config
    S = int(cfg.input_size)
    pre = train_config.precomputed_synthetic_data
    if pre is not None:
        train_x = list(pre["train_x"])
        train_y = list(pre["train_y"])
        train_m = list(pre["train_m"])
        train_has_lbl = [True] * len(train_x)
        train_sample_w = [1.0] * len(train_x)
        val_x = list(pre["val_x"])
        val_y = list(pre["val_y"])
        val_m = list(pre["val_m"])
        log_fn(
            f"Using precomputed synthetic 3D atlas dataset ({len(train_x)} train / {len(val_x)} val)..."
        )
        return (
            train_x,
            train_y,
            train_m,
            train_has_lbl,
            train_sample_w,
            val_x,
            val_y,
            val_m,
        )

    log_fn(
        f"Synthesizing {train_config.num_train_samples} train + "
        f"{train_config.num_val_samples} val 3D mouse atlas crops "
        f"({S}x{S}, granularity={cfg.granularity}, view={cfg.camera_view})..."
    )
    prog_fn(4, "Generating synthetic 3D mouse training samples...")

    train_x: List[np.ndarray] = []
    train_y: List[np.ndarray] = []
    train_m: List[np.ndarray] = []
    train_has_lbl: List[bool] = []
    train_sample_w: List[float] = []

    pol_p = float(getattr(train_config, "polarity_invert_prob", 0.0) or 0.0)
    wash_p = float(getattr(train_config, "bg_washout_prob", 0.0) or 0.0)
    tailless_p = float(getattr(train_config, "dual_scale_tailless_prob", 0.0) or 0.0)

    for _idx in range(int(train_config.num_train_samples)):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Training cancelled by user.")
        rendered, syn_rgb = atlas.sample_random_training_example(
            rng_train,
            image_size=(S, S),
            granularity=cfg.granularity,
            camera_view=cfg.camera_view,
            include_tail_prob=train_config.include_tail_prob,
        )
        m_tr, p_tr = _maybe_strip_tail_for_trunk_zoom(
            rendered.binary_mask,
            rendered.part_map,
            cfg.part_names,
            rng_train,
            prob=tailless_p,
        )
        rgb_tr = (
            _augment_photometric_domain(
                syn_rgb,
                rng_train,
                polarity_invert_prob=pol_p,
                bg_washout_prob=wash_p,
            )
            if (pol_p > 0.0 or wash_p > 0.0)
            else syn_rgb
        )
        xf, yf, mf = _prepare_training_sample(
            m_tr,
            p_tr,
            rgb_tr,
            cfg,
            rng_train,
            is_train=True,
            rgb_dropout_prob=train_config.rgb_dropout_prob,
            true_yaw_deg=rendered.pose.yaw_deg,
        )
        train_x.append(xf)
        train_y.append(yf)
        train_m.append(mf)
        train_has_lbl.append(True)
        train_sample_w.append(1.0)

    # Optional extra labeled digital-twin crops (e.g., MuJoCo+Blender / DT-v4 pure-synthetic)
    extra_samples = list(getattr(train_config, "extra_labeled_samples", None) or ())
    for e_rgb, e_mask, e_pmap in extra_samples:
        m_bool = np.asarray(e_mask, dtype=bool)
        p_u8 = np.where(m_bool, np.asarray(e_pmap, dtype=np.uint8), 0)
        m_tr, p_tr = _maybe_strip_tail_for_trunk_zoom(
            m_bool, p_u8, cfg.part_names, rng_train, prob=tailless_p
        )
        yaw_gt = _estimate_gt_anterior_yaw_deg(p_tr, cfg.part_names)
        rgb_tr = _augment_photometric_domain(
            e_rgb,
            rng_train,
            polarity_invert_prob=pol_p,
            bg_washout_prob=wash_p,
        )
        xf, yf, mf = _prepare_training_sample(
            m_tr,
            p_tr,
            rgb_tr,
            cfg,
            rng_train,
            is_train=True,
            rgb_dropout_prob=train_config.rgb_dropout_prob,
            true_yaw_deg=yaw_gt,
        )
        train_x.append(xf)
        train_y.append(yf)
        train_m.append(mf)
        train_has_lbl.append(True)
        train_sample_w.append(1.0)

    val_x: List[np.ndarray] = []
    val_y: List[np.ndarray] = []
    val_m: List[np.ndarray] = []
    for _ in range(int(train_config.num_val_samples)):
        rendered, syn_rgb = atlas.sample_random_training_example(
            rng_val,
            image_size=(S, S),
            granularity=cfg.granularity,
            camera_view=cfg.camera_view,
            include_tail_prob=train_config.include_tail_prob,
        )
        xf, yf, mf = _prepare_training_sample(
            rendered.binary_mask,
            rendered.part_map,
            syn_rgb,
            cfg,
            rng_val,
            is_train=False,
            rgb_dropout_prob=0.0,
            true_yaw_deg=rendered.pose.yaw_deg,
        )
        val_x.append(xf)
        val_y.append(yf)
        val_m.append(mf)

    return (
        train_x,
        train_y,
        train_m,
        train_has_lbl,
        train_sample_w,
        val_x,
        val_y,
        val_m,
    )


def train_mouse_part_morph_net(
    train_config: MorphNetTrainConfig,
    *,
    log_callback: Optional[Callable[[str], None]] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> MorphNetTrainingReport:
    """Train/optimize :class:`MousePartMorphNet` on 3D Mouse Atlas + optional Cutie masks."""
    from annolid.segmentation.mouse_part_network import (
        MorphNetTrainingReport,
        _flip_input_180_torch,
        _require_torch,
        build_mouse_part_morph_net,
        compute_morph_net_loss,
        count_model_parameters,
        export_morph_net_onnx,
        load_morph_net_checkpoint,
        resolve_morph_device,
        save_morph_net_checkpoint,
        verify_morph_net_onnx_parity,
    )

    torch = _require_torch()
    t0 = time.perf_counter()

    def _log(msg: str) -> None:
        if log_callback is not None:
            log_callback(str(msg))

    def _prog(pct: int, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(int(max(0, min(100, pct))), str(msg))

    cfg = train_config.model_config
    device = resolve_morph_device(train_config.device)
    rng_train = np.random.default_rng(int(train_config.seed))
    rng_val = np.random.default_rng(int(train_config.seed) + 9973)
    torch.manual_seed(int(train_config.seed))

    atlas = Mouse3DAtlas()
    S = int(cfg.input_size)

    (
        train_x,
        train_y,
        train_m,
        train_has_lbl,
        train_sample_w,
        val_x,
        val_y,
        val_m,
    ) = _build_morph_net_base_dataset(
        train_config,
        atlas,
        rng_train,
        rng_val,
        log_fn=_log,
        prog_fn=_prog,
        cancel_event=cancel_event,
    )

    # Optional adaptation/distillation from real Cutie instance masks via ANTs 3D SyN
    num_cutie_adapted = 0
    raw_cutie_crops = list(train_config.cutie_adaptation_crops or ())
    if raw_cutie_crops:
        _log(
            f"Distilling ANTs 3D Atlas SyN pseudo-labels on {len(raw_cutie_crops)} "
            "real Cutie instance mask(s)..."
        )
        _prog(14, "Running ANTs 3D Atlas SyN distillation on Cutie masks...")
        syn_reg = ANTsMouseAtlasRegistrar(
            ANTsRegistrationConfig(
                camera_view=cfg.camera_view,
                granularity=cfg.granularity,
                work_size=S,
                pyramid_sizes=(max(32, S // 2), S),
                syn_iterations=(12, 8),
            ),
            atlas=atlas,
        )
        for c_idx, (c_rgb, c_mask) in enumerate(raw_cutie_crops):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Training cancelled by user.")
            res_pair = syn_reg.register_instance(
                c_rgb,
                c_mask,
                instance_label=f"adapt_{c_idx}",
                crop_size=max(S, 128),
            )
            if res_pair is None:
                continue
            crop_obj, reg_res = res_pair
            sq_m = reg_res.square_fixed_mask
            if not np.any(sq_m):
                continue
            mapping = _build_square_mapping(
                crop_obj.work_mask, square_size=S, pad_ratio=0.24
            )
            sq_rgb = _crop_to_square(
                crop_obj.work_rgb,
                mapping,
                interpolation=cv2.INTER_LINEAR,
                border_value=0,
            ).astype(np.uint8)
            high_conf = float(reg_res.metrics.dice_final) >= float(
                train_config.cutie_min_syn_dice
            )
            if high_conf:
                pseudo_p = np.where(
                    sq_m,
                    np.argmax(reg_res.square_part_probs, axis=0) + 1,
                    0,
                ).astype(np.uint8)
            else:
                pseudo_p = np.zeros((S, S), dtype=np.uint8)
            xf, yf, mf = _prepare_training_sample(
                sq_m,
                pseudo_p,
                sq_rgb,
                cfg,
                rng_train,
                is_train=True,
                rgb_dropout_prob=train_config.rgb_dropout_prob * 0.5,
                true_yaw_deg=reg_res.fitted_pose.yaw_deg,
            )
            train_x.append(xf)
            train_y.append(yf)
            train_m.append(mf)
            train_has_lbl.append(high_conf)
            train_sample_w.append(
                max(0.0, float(train_config.cutie_pseudo_weight)) if high_conf else 0.0
            )
            num_cutie_adapted += 1

    tx_t = torch.from_numpy(np.stack(train_x, axis=0))
    ty_t = torch.from_numpy(np.stack(train_y, axis=0))
    tm_t = torch.from_numpy(np.stack(train_m, axis=0))
    th_t = torch.tensor(train_has_lbl, dtype=torch.bool)
    tw_t = torch.tensor(train_sample_w, dtype=torch.float32)

    vx_t = torch.from_numpy(np.stack(val_x, axis=0))
    vy_t = torch.from_numpy(np.stack(val_y, axis=0))
    vm_t = torch.from_numpy(np.stack(val_m, axis=0))

    model = build_mouse_part_morph_net(cfg).to(device)
    param_count = count_model_parameters(model)
    _log(
        f"Built MousePartMorphNet ({cfg.preset}, {param_count:,} params) on {device}. "
        f"Training {train_config.epochs} epoch(s)..."
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config.learning_rate),
        weight_decay=float(train_config.weight_decay),
    )
    epochs = max(1, int(train_config.epochs))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=float(train_config.learning_rate) * 0.05
    )

    n_train = tx_t.shape[0]
    bs = max(2, min(int(train_config.batch_size), n_train))
    best_val_dice = -1.0
    best_val_loss = float("inf")
    best_epoch = 1
    best_state: Optional[Dict[str, Any]] = None
    history: List[Dict[str, float]] = []

    for ep in range(1, epochs + 1):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Training cancelled by user.")
        model.train()
        perm = torch.randperm(n_train)
        tr_loss_acc = 0.0
        tr_dice_acc = 0.0
        n_batches = 0

        for start in range(0, n_train, bs):
            idx_b = perm[start : start + bs]
            xb = tx_t[idx_b].to(device)
            yb = ty_t[idx_b].to(device)
            mb = tm_t[idx_b].to(device)
            hb = th_t[idx_b].to(device)
            wb = tw_t[idx_b].to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            pol_neg = (
                model.predict_polarity_logit(_flip_input_180_torch(xb))
                if (
                    cfg.use_polarity_head
                    and float(train_config.polarity_loss_weight) > 0.0
                )
                else None
            )
            eff_sil_w, eff_sm_w, eff_jac_w = _effective_svf_loss_weights(
                cfg, train_config
            )
            loss, stats = compute_morph_net_loss(
                out,
                yb,
                mb,
                has_part_label=hb,
                sample_weights=wb,
                silhouette_weight=eff_sil_w,
                smoothness_weight=eff_sm_w,
                jacobian_weight=eff_jac_w,
                polarity_neg_logit=pol_neg,
                polarity_weight=(
                    float(train_config.polarity_loss_weight)
                    if cfg.use_polarity_head
                    else 0.0
                ),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()

            tr_loss_acc += stats["total"]
            tr_dice_acc += stats["fg_dice"]
            n_batches += 1

        scheduler.step()
        train_loss = tr_loss_acc / max(1, n_batches)
        train_dice = tr_dice_acc / max(1, n_batches)

        # Validation evaluation under torch.inference_mode()
        model.eval()
        val_loss_acc = 0.0
        val_dice_acc = 0.0
        val_sil_acc = 0.0
        n_val_b = 0
        with torch.inference_mode():
            for start in range(0, vx_t.shape[0], bs):
                xb = vx_t[start : start + bs].to(device)
                yb = vy_t[start : start + bs].to(device)
                mb = vm_t[start : start + bs].to(device)
                out = model(xb)
                eff_sil_w, eff_sm_w, eff_jac_w = _effective_svf_loss_weights(
                    cfg, train_config
                )
                _vl, vstats = compute_morph_net_loss(
                    out,
                    yb,
                    mb,
                    silhouette_weight=eff_sil_w,
                    smoothness_weight=eff_sm_w,
                    jacobian_weight=eff_jac_w,
                    polarity_weight=0.0,
                )
                val_loss_acc += vstats["total"]
                val_dice_acc += vstats["fg_dice"]
                val_sil_acc += vstats["sil_dice"]
                n_val_b += 1

        val_loss = val_loss_acc / max(1, n_val_b)
        val_dice = val_dice_acc / max(1, n_val_b)
        val_sil = val_sil_acc / max(1, n_val_b)

        row = {
            "epoch": float(ep),
            "train_loss": round(train_loss, 4),
            "train_dice": round(train_dice, 4),
            "val_loss": round(val_loss, 4),
            "val_dice": round(val_dice, 4),
            "val_sil_dice": round(val_sil, 4),
        }
        history.append(row)

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_val_loss = val_loss
            best_epoch = ep
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

        pct = 20 + int(round(75.0 * float(ep) / float(epochs)))
        _prog(
            pct, f"Epoch {ep}/{epochs} — val_dice={val_dice:.3f}, loss={val_loss:.3f}"
        )
        _log(
            f"Epoch {ep:02d}/{epochs:02d} | train_loss={train_loss:.4f} "
            f"train_dice={train_dice:.3f} | val_loss={val_loss:.4f} "
            f"val_dice={val_dice:.3f} | warp_sil_dice={val_sil:.3f}"
        )

    if best_state is not None and bool(
        getattr(train_config, "select_best_on_val", True)
    ):
        model.load_state_dict(best_state, strict=True)

    ckpt_path_str: Optional[str] = None
    ckpt_size_kb = 0.0
    if train_config.save_path is not None:
        saved = save_morph_net_checkpoint(
            model,
            train_config.save_path,
            metadata={
                "param_count": param_count,
                "best_epoch": best_epoch,
                "best_val_dice": round(best_val_dice, 4),
                "best_val_loss": round(best_val_loss, 4),
                "num_synthetic_train": int(train_config.num_train_samples),
                "num_cutie_adapted": int(num_cutie_adapted),
            },
            fp16=True,
        )
        ckpt_path_str = str(saved)
        ckpt_size_kb = round(saved.stat().st_size / 1024.0, 2)
        _log(f"Saved compact FP16 checkpoint ({ckpt_size_kb:.1f} KB) to {saved}")

    onnx_path_str: Optional[str] = None
    onnx_parity: Optional[float] = None
    if train_config.export_onnx_path is not None:
        try:
            export_src = model
            if ckpt_path_str is not None:
                export_src, _ = load_morph_net_checkpoint(ckpt_path_str, device="cpu")
            exported = export_morph_net_onnx(
                export_src,
                train_config.export_onnx_path,
                metadata={
                    "param_count": param_count,
                    "best_epoch": best_epoch,
                    "best_val_dice": round(best_val_dice, 4),
                    "best_val_loss": round(best_val_loss, 4),
                },
            )
            onnx_path_str = str(exported)
            try:
                onnx_parity = round(
                    float(verify_morph_net_onnx_parity(export_src, exported)), 8
                )
            except Exception:
                onnx_parity = None
            _log(f"Exported ONNX model to {exported}")
        except Exception as exc:
            _log(f"[WARN] ONNX export skipped/failed: {exc}")

    elapsed = time.perf_counter() - t0
    _prog(100, f"Training complete (best val Dice {best_val_dice:.3f})")

    return MorphNetTrainingReport(
        checkpoint_path=ckpt_path_str,
        onnx_path=onnx_path_str,
        device_used=device,
        param_count=param_count,
        checkpoint_size_kb=ckpt_size_kb,
        best_epoch=best_epoch,
        best_val_dice=round(best_val_dice, 4),
        best_val_loss=round(best_val_loss, 4),
        final_train_loss=round(history[-1]["train_loss"], 4) if history else 0.0,
        num_synthetic_train=int(len(train_x) - num_cutie_adapted),
        num_cutie_adapted=int(num_cutie_adapted),
        elapsed_sec=round(elapsed, 2),
        onnx_max_abs_diff=onnx_parity,
        history=history,
        model_config=asdict(cfg),
    )


def _estimate_gt_anterior_yaw_deg(
    part_map: np.ndarray,
    part_names: Sequence[str],
) -> Optional[float]:
    """Estimate ground-truth anterior heading angle (deg) from labeled part centroids."""
    name_to_id = {str(n): idx + 1 for idx, n in enumerate(part_names)}
    ant_ids = [
        name_to_id[k]
        for k in ("head", "snout", "ear", "left_ear", "right_ear")
        if k in name_to_id
    ]
    post_ids = [name_to_id[k] for k in ("torso", "tail") if k in name_to_id]
    if not ant_ids or not post_ids:
        return None
    ant_m = np.isin(part_map, ant_ids)
    post_m = np.isin(part_map, post_ids)
    if not np.any(ant_m) or not np.any(post_m):
        return None
    ay, ax = np.nonzero(ant_m)
    py, px = np.nonzero(post_m)
    dx = float(ax.mean() - px.mean())
    dy = float(ay.mean() - py.mean())
    if math.hypot(dx, dy) < 1.5:
        return None
    return math.degrees(math.atan2(dy, dx))


def _maybe_strip_tail_for_trunk_zoom(
    mask_bool: np.ndarray,
    part_u8: np.ndarray,
    part_names: Sequence[str],
    rng: np.random.Generator,
    *,
    prob: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Randomly crop away tail pixels during training to match dual-scale trunk zoom."""
    if float(prob) <= 0.0 or float(rng.random()) >= float(prob):
        return mask_bool, part_u8
    if "tail" not in part_names:
        return mask_bool, part_u8
    tail_id = list(part_names).index("tail") + 1
    non_tail = mask_bool & (part_u8 != tail_id)
    if int(np.count_nonzero(non_tail)) < 32:
        return mask_bool, part_u8
    p_new = np.where(non_tail, part_u8, 0).astype(np.uint8)
    return non_tail, p_new


def _augment_photometric_domain(
    rgb: Optional[np.ndarray],
    rng: np.random.Generator,
    *,
    polarity_invert_prob: float = 0.0,
    bg_washout_prob: float = 0.0,
) -> Optional[np.ndarray]:
    """Apply photometric, IR-monochrome, polarity-inversion, and bright-coat washout aug."""
    if rgb is None or rgb.size == 0:
        return rgb
    arr = rgb.astype(np.float32)
    # 20% probability: simulate IR / monochrome night-vision camera
    if float(rng.random()) < 0.20:
        gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        arr = np.stack([gray, gray, gray], axis=-1)
    alpha = float(rng.uniform(0.75, 1.28))
    beta = float(rng.uniform(-24.0, 24.0))
    arr = arr * alpha + beta
    if float(rng.random()) < 0.35:
        arr = arr + rng.normal(0.0, float(rng.uniform(2.0, 7.0)), size=arr.shape)
    arr = np.clip(arr, 0.0, 255.0)

    # Optional coat-polarity inversion (255 - I) & bright-coat IR washout invariance
    p_inv = max(0.0, float(polarity_invert_prob))
    p_wash = max(0.0, float(bg_washout_prob))
    if p_inv > 0.0 or p_wash > 0.0:
        r = float(rng.random())
        if r < p_inv:
            arr = 255.0 - arr
            if float(rng.random()) < 0.35:
                g = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
                arr = np.stack([g, g, g], axis=-1)
        elif r < p_inv + p_wash:
            gain = float(rng.uniform(0.65, 0.90))
            lift = float(rng.uniform(25.0, 68.0))
            arr = arr * gain + lift
    return np.clip(arr, 0.0, 255.0).astype(np.uint8)


def fine_tune_mouse_part_morph_net(
    labeled_samples: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    val_samples: Optional[Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    base_checkpoint: Optional[str | Path] = None,
    model_config: Optional[MousePartMorphNetConfig] = None,
    epochs: int = 24,
    batch_size: int = 16,
    learning_rate: float = 1.5e-3,
    weight_decay: float = 1e-4,
    rgb_dropout_prob: float = 0.18,
    photometric_aug: bool = True,
    polarity_invert_prob: float = 0.0,
    bg_washout_prob: float = 0.0,
    dual_scale_tailless_prob: float = 0.0,
    select_best_on_val: bool = True,
    atlas_replay_samples: int = 0,
    anchor_weight: float = 1e-3,
    silhouette_loss_weight: float = 0.35,
    smoothness_loss_weight: float = 0.08,
    jacobian_loss_weight: float = 1.5,
    polarity_loss_weight: float = 0.18,
    device: Optional[str] = None,
    seed: int = 42,
    save_path: Optional[str | Path] = None,
    export_onnx_path: Optional[str | Path] = None,
) -> Tuple[Any, MorphNetTrainingReport]:
    """Fine-tune a 3D-atlas-pretrained (or fresh) :class:`MousePartMorphNet` on labeled masks.

    Each item in ``labeled_samples`` / ``val_samples`` is ``(rgb_crop, inst_mask, part_map)``
    where ``part_map`` encodes ``0=background, 1..K=model_config.part_names``.
    Setting ``atlas_replay_samples > 0`` mixes synthetic 3D Mouse Atlas samples alongside
    labeled target samples to preserve OOD generalization in low-label (few-shot) regimes.
    """
    from annolid.segmentation.mouse_part_network import (
        MorphNetTrainingReport,
        MousePartMorphNetConfig,
        _flip_input_180_torch,
        _require_torch,
        build_mouse_part_morph_net,
        compute_morph_net_loss,
        count_model_parameters,
        export_morph_net_onnx,
        load_morph_net_checkpoint,
        resolve_morph_device,
        save_morph_net_checkpoint,
    )

    torch = _require_torch()
    t0 = time.perf_counter()
    if not labeled_samples:
        raise ValueError("labeled_samples must contain at least one labeled instance.")

    if base_checkpoint is not None:
        model, _meta = load_morph_net_checkpoint(base_checkpoint, device="cpu")
        cfg = model.cfg
    else:
        cfg = model_config or MousePartMorphNetConfig.from_preset("balanced")
        model = build_mouse_part_morph_net(cfg)

    dev = resolve_morph_device(device)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    rng = np.random.default_rng(int(seed))

    S = int(cfg.input_size)
    # Build oversampled augmented training pool so both few-shot & large-N runs get clean+augmented coverage
    copies_per_sample = max(
        2, min(16, int(math.ceil(64.0 / max(1, len(labeled_samples)))))
    )
    train_x: List[np.ndarray] = []
    train_y: List[np.ndarray] = []
    train_m: List[np.ndarray] = []

    for rgb_raw, mask_raw, pmap_raw in labeled_samples:
        m_bool = np.asarray(mask_raw, dtype=bool)
        p_u8 = np.where(m_bool, np.asarray(pmap_raw, dtype=np.uint8), 0)
        for rep_i in range(copies_per_sample):
            m_tr, p_tr = _maybe_strip_tail_for_trunk_zoom(
                m_bool,
                p_u8,
                cfg.part_names,
                rng,
                prob=float(dual_scale_tailless_prob) if rep_i > 0 else 0.0,
            )
            yaw_gt = _estimate_gt_anterior_yaw_deg(p_tr, cfg.part_names)
            rgb_aug = (
                _augment_photometric_domain(
                    rgb_raw,
                    rng,
                    polarity_invert_prob=float(polarity_invert_prob),
                    bg_washout_prob=float(bg_washout_prob),
                )
                if (photometric_aug and rep_i > 0)
                else rgb_raw
            )
            xf, yf, mf = _prepare_training_sample(
                m_tr,
                p_tr,
                rgb_aug,
                cfg,
                rng,
                is_train=True,
                rgb_dropout_prob=float(rgb_dropout_prob),
                true_yaw_deg=yaw_gt,
            )
            train_x.append(xf)
            train_y.append(yf)
            train_m.append(mf)

    # Optional synthetic 3D Mouse Atlas replay to preserve anatomical & OOD generalization
    n_replay = max(0, int(atlas_replay_samples))
    if n_replay > 0:
        atlas = Mouse3DAtlas()
        for _ in range(n_replay):
            rendered, syn_rgb = atlas.sample_random_training_example(
                rng,
                image_size=(S, S),
                granularity=cfg.granularity,
                camera_view=cfg.camera_view,
            )
            xf, yf, mf = _prepare_training_sample(
                rendered.binary_mask,
                rendered.part_map,
                syn_rgb,
                cfg,
                rng,
                is_train=True,
                rgb_dropout_prob=float(rgb_dropout_prob),
                true_yaw_deg=rendered.pose.yaw_deg,
            )
            train_x.append(xf)
            train_y.append(yf)
            train_m.append(mf)

    val_src = val_samples if val_samples else labeled_samples
    val_x: List[np.ndarray] = []
    val_y: List[np.ndarray] = []
    val_m: List[np.ndarray] = []
    rng_val = np.random.default_rng(int(seed) + 777)
    for rgb_raw, mask_raw, pmap_raw in val_src:
        m_bool = np.asarray(mask_raw, dtype=bool)
        p_u8 = np.where(m_bool, np.asarray(pmap_raw, dtype=np.uint8), 0)
        yaw_gt = _estimate_gt_anterior_yaw_deg(p_u8, cfg.part_names)
        xf, yf, mf = _prepare_training_sample(
            m_bool,
            p_u8,
            rgb_raw,
            cfg,
            rng_val,
            is_train=False,
            rgb_dropout_prob=0.0,
            true_yaw_deg=yaw_gt,
        )
        val_x.append(xf)
        val_y.append(yf)
        val_m.append(mf)

    tx_t = torch.from_numpy(np.stack(train_x, axis=0))
    ty_t = torch.from_numpy(np.stack(train_y, axis=0))
    tm_t = torch.from_numpy(np.stack(train_m, axis=0))
    vx_t = torch.from_numpy(np.stack(val_x, axis=0))
    vy_t = torch.from_numpy(np.stack(val_y, axis=0))
    vm_t = torch.from_numpy(np.stack(val_m, axis=0))

    model = model.to(dev)
    anchor_params: Optional[Dict[str, Any]] = None
    if base_checkpoint is not None and float(anchor_weight) > 0.0:
        anchor_params = {
            name: p.detach().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }
    param_count = count_model_parameters(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )
    ep_total = max(1, int(epochs))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=ep_total, eta_min=float(learning_rate) * 0.05
    )

    n_train = tx_t.shape[0]
    bs = max(2, min(int(batch_size), n_train))
    eff_sil_w, eff_sm_w, eff_jac_w = _resolve_svf_loss_weights(
        cfg.head_mode,
        silhouette_loss_weight=silhouette_loss_weight,
        smoothness_loss_weight=smoothness_loss_weight,
        jacobian_loss_weight=jacobian_loss_weight,
    )
    eff_pol_w = float(polarity_loss_weight) if cfg.use_polarity_head else 0.0

    best_val_dice = -1.0
    best_val_loss = float("inf")
    best_epoch = 1
    best_state: Optional[Dict[str, Any]] = None
    history: List[Dict[str, float]] = []

    for ep in range(1, ep_total + 1):
        model.train()
        perm = torch.randperm(n_train)
        tr_loss_acc = 0.0
        tr_dice_acc = 0.0
        n_b = 0
        for start in range(0, n_train, bs):
            idx_b = perm[start : start + bs]
            xb = tx_t[idx_b].to(dev)
            yb = ty_t[idx_b].to(dev)
            mb = tm_t[idx_b].to(dev)
            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            pol_neg = (
                model.predict_polarity_logit(_flip_input_180_torch(xb))
                if eff_pol_w > 0.0
                else None
            )
            loss, stats = compute_morph_net_loss(
                out,
                yb,
                mb,
                silhouette_weight=eff_sil_w,
                smoothness_weight=eff_sm_w,
                jacobian_weight=eff_jac_w,
                polarity_neg_logit=pol_neg,
                polarity_weight=eff_pol_w,
            )
            if anchor_params is not None:
                anc_pen = torch.zeros((), device=dev)
                for pname, p in model.named_parameters():
                    if pname in anchor_params:
                        diff = p - anchor_params[pname]
                        anc_pen = anc_pen + (diff * diff).mean()
                loss = loss + float(anchor_weight) * anc_pen
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()
            tr_loss_acc += stats["total"]
            tr_dice_acc += stats["fg_dice"]
            n_b += 1
        scheduler.step()

        model.eval()
        vl_acc = 0.0
        vd_acc = 0.0
        vs_acc = 0.0
        n_vb = 0
        with torch.inference_mode():
            for start in range(0, vx_t.shape[0], bs):
                xb = vx_t[start : start + bs].to(dev)
                yb = vy_t[start : start + bs].to(dev)
                mb = vm_t[start : start + bs].to(dev)
                out = model(xb)
                _vl, vstats = compute_morph_net_loss(
                    out,
                    yb,
                    mb,
                    silhouette_weight=eff_sil_w,
                    smoothness_weight=eff_sm_w,
                    jacobian_weight=eff_jac_w,
                    polarity_weight=0.0,
                )
                vl_acc += vstats["total"]
                vd_acc += vstats["fg_dice"]
                vs_acc += vstats["sil_dice"]
                n_vb += 1

        val_loss = vl_acc / max(1, n_vb)
        val_dice = vd_acc / max(1, n_vb)
        history.append(
            {
                "epoch": float(ep),
                "train_loss": round(tr_loss_acc / max(1, n_b), 4),
                "train_dice": round(tr_dice_acc / max(1, n_b), 4),
                "val_loss": round(val_loss, 4),
                "val_dice": round(val_dice, 4),
                "val_sil_dice": round(vs_acc / max(1, n_vb), 4),
            }
        )
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_val_loss = val_loss
            best_epoch = ep
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

    if best_state is not None and bool(select_best_on_val):
        model.load_state_dict(best_state, strict=True)
    model.eval()

    ckpt_str: Optional[str] = None
    ckpt_kb = 0.0
    if save_path is not None:
        base_sha: Optional[str] = None
        if base_checkpoint:
            bp = Path(base_checkpoint)
            if bp.is_file():
                base_sha = hashlib.sha256(bp.read_bytes()).hexdigest()[:16]
        saved = save_morph_net_checkpoint(
            model,
            save_path,
            metadata={
                "param_count": param_count,
                "best_epoch": best_epoch,
                "best_val_dice": round(best_val_dice, 4),
                "num_labeled": len(labeled_samples),
                "atlas_replay_samples": n_replay,
                "base_checkpoint": (
                    Path(base_checkpoint).name if base_checkpoint else None
                ),
                "base_checkpoint_sha256": base_sha,
            },
            fp16=True,
        )
        ckpt_str = str(saved)
        ckpt_kb = round(saved.stat().st_size / 1024.0, 2)

    onnx_str: Optional[str] = None
    if export_onnx_path is not None:
        onnx_str = str(export_morph_net_onnx(model, export_onnx_path))

    report = MorphNetTrainingReport(
        checkpoint_path=ckpt_str,
        onnx_path=onnx_str,
        device_used=dev,
        param_count=param_count,
        checkpoint_size_kb=ckpt_kb,
        best_epoch=best_epoch,
        best_val_dice=round(best_val_dice, 4),
        best_val_loss=round(best_val_loss, 4),
        final_train_loss=history[-1]["train_loss"] if history else 0.0,
        num_synthetic_train=n_replay,
        num_cutie_adapted=len(labeled_samples),
        elapsed_sec=round(time.perf_counter() - t0, 2),
        history=history,
        model_config=asdict(cfg),
    )
    return model, report


__all__ = [
    "_augment_cutie_mask_edges",
    "_augment_photometric_domain",
    "_estimate_gt_anterior_yaw_deg",
    "_prepare_training_sample",
    "fine_tune_mouse_part_morph_net",
    "generate_synthetic_morph_dataset",
    "train_mouse_part_morph_net",
]
