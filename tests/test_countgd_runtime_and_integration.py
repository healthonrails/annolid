"""Deterministic unit, compatibility, and GUI regression tests for CountGD."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import textwrap
import threading
import types
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from annolid.detector.countgd_runtime import (
    BERT_BASE_UNCASED_CONFIG,
    COUNTGD_AUTO_TILE_DENSITY_THRESHOLD,
    COUNTGD_CHECKPOINT_FILENAME,
    COUNTGD_CHECKPOINT_MD5,
    COUNTGD_EXEMPLAR_TOKEN_ID,
    compute_countgd_resize_size,
    compute_tile_windows,
    filter_and_score_countgd_outputs,
    load_countgd_config,
    normalize_exemplar_boxes,
    offset_tile_candidates,
    resolve_countgd_bert_source,
    resolve_countgd_checkpoint_path,
    select_countgd_token_indices,
)
from annolid.utils.cancellation import InferenceCancelledError
from annolid.utils.prompts import DetectionBoxCandidate

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Lean-install import isolation
# ---------------------------------------------------------------------------


def test_countgd_runtime_and_wrapper_import_without_optional_extras() -> None:
    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        BLOCKED = {
            "torch",
            "torchvision",
            "transformers",
            "timm",
            "matplotlib",
            "scipy",
            "pycocotools",
            "addict",
            "yapf",
            "qtpy",
            "PySide6",
            "PyQt5",
            "annolid.gui",
        }

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                root = fullname.split(".", 1)[0]
                if root in BLOCKED or fullname in BLOCKED or fullname.startswith("annolid.gui."):
                    raise ModuleNotFoundError(f"Blocked: {fullname}", name=fullname)
                return None

        sys.meta_path.insert(0, Blocker())
        for mod_name in (
            "annolid.detector",
            "annolid.detector.countgd_runtime",
            "annolid.detector.countgd.predict",
        ):
            importlib.import_module(mod_name)

        import annolid.detector as det
        assert det.DEFAULT_COUNTGD_CONF_THRESH == 0.23
        assert callable(det.compute_tile_windows)
        assert callable(det.normalize_exemplar_boxes)
        assert callable(det.resolve_countgd_checkpoint_path)
        print("COUNTGD_LEAN_OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "COUNTGD_LEAN_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Safe literal config loader (zero addict/yapf requirement)
# ---------------------------------------------------------------------------


def test_load_countgd_config_parses_cfg_app_and_base_inheritance(
    tmp_path: Path,
) -> None:
    cfg_app = REPO_ROOT / "annolid" / "detector" / "countgd" / "cfg_app.py"
    parsed = load_countgd_config(cfg_app)
    assert parsed["modelname"] == "groundingdino"
    assert parsed["backbone"] == "swin_B_384_22k"
    assert parsed["num_queries"] == 900
    assert parsed["box_threshold"] == pytest.approx(0.23)
    assert parsed["nms_iou_threshold"] == -1
    assert isinstance(parsed["label_list"], list) and len(parsed["label_list"]) > 50

    base_py = tmp_path / "base.py"
    base_py.write_text("alpha = 1\nbeta = [1, 2]\n", encoding="utf-8")
    child_py = tmp_path / "child.py"
    child_py.write_text(
        "_base_ = 'base.py'\nbeta = [3, 4]\ngamma: float = 0.25\n",
        encoding="utf-8",
    )
    merged = load_countgd_config(child_py)
    assert merged == {"alpha": 1, "beta": [3, 4], "gamma": 0.25}

    cfg_json = tmp_path / "cfg.json"
    cfg_json.write_text(
        '{"modelname": "groundingdino", "num_queries": 300}', encoding="utf-8"
    )
    assert load_countgd_config(cfg_json)["num_queries"] == 300

    with pytest.raises(FileNotFoundError):
        load_countgd_config(tmp_path / "does_not_exist.py")


# ---------------------------------------------------------------------------
# 3. Checkpoint discovery, Model Zoo parity, and wheel-bundled BERT source
# ---------------------------------------------------------------------------


def test_resolve_countgd_checkpoint_prefers_existing_and_guards_custom_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    models_dir = tmp_path / "models"
    cache_dir = tmp_path / "cache"
    countgd_dir = tmp_path / "countgd"
    countgd_dir.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("ANNOLID_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("ANNOLID_CACHE_DIR", str(cache_dir))

    # 1. Explicit custom missing path raises FileNotFoundError instead of downloading
    with pytest.raises(FileNotFoundError, match="CountGD checkpoint not found"):
        resolve_countgd_checkpoint_path(
            tmp_path / "custom_missing.pth",
            countgd_dir=countgd_dir,
        )

    # 2. Explicit custom existing path is returned verbatim
    custom_ckpt = tmp_path / "my_finetuned_countgd.pth"
    custom_ckpt.write_bytes(b"custom-weights")
    assert resolve_countgd_checkpoint_path(custom_ckpt, countgd_dir=countgd_dir) == str(
        custom_ckpt.resolve()
    )

    # 3. Model Zoo downloaded checkpoint is discovered with ZERO network call
    zoo_ckpt = models_dir / "countgd_dense_counting" / COUNTGD_CHECKPOINT_FILENAME
    zoo_ckpt.parent.mkdir(parents=True, exist_ok=True)
    zoo_ckpt.write_bytes(b"zoo-weights")

    called_download = {"count": 0}
    monkeypatch.setattr(
        "annolid.detector.checkpoints.cancellable_download_file",
        lambda *_a, **_kw: called_download.__setitem__(
            "count", called_download["count"] + 1
        )
        or "",
    )
    resolved = resolve_countgd_checkpoint_path(
        COUNTGD_CHECKPOINT_FILENAME, countgd_dir=countgd_dir
    )
    assert resolved == str(zoo_ckpt.resolve())
    assert called_download["count"] == 0

    # 4. Pre-set stop_event aborts immediately
    stop = threading.Event()
    stop.set()
    with pytest.raises(InferenceCancelledError):
        resolve_countgd_checkpoint_path(
            COUNTGD_CHECKPOINT_FILENAME,
            countgd_dir=countgd_dir,
            stop_event=stop,
        )


def test_resolve_countgd_bert_source_falls_back_to_wheel_bundled_tokenizer(
    tmp_path: Path,
) -> None:
    empty_countgd_dir = tmp_path / "wheel_countgd"
    empty_countgd_dir.mkdir(parents=True)
    source = resolve_countgd_bert_source(empty_countgd_dir)
    assert source.endswith("bert_base_uncased_tokenizer.json")
    assert Path(source).is_file()
    assert BERT_BASE_UNCASED_CONFIG["hidden_size"] == 768

    # Complete local BERT directory takes precedence when present
    local_bert = empty_countgd_dir / "checkpoints" / "bert-base-uncased"
    local_bert.mkdir(parents=True)
    (local_bert / "config.json").write_text("{}", encoding="utf-8")
    (local_bert / "vocab.txt").write_text("[PAD]\n", encoding="utf-8")
    assert resolve_countgd_bert_source(empty_countgd_dir) == str(local_bert.resolve())


# ---------------------------------------------------------------------------
# 4. Exemplar sanitization, token-aware scoring, and tiling math
# ---------------------------------------------------------------------------


def test_normalize_exemplar_boxes_and_resize_math() -> None:
    boxes = normalize_exemplar_boxes(
        [
            [80, 90, 20, 10],  # reversed -> swapped
            [-10, -5, 250, 120],  # clamped to 200x100
            [10, 10, 2.0, 50, 60, 3.0],  # legacy 6-tuple
            [10, 10, 1.0, 50, 60, 3.0],  # wrong tag -> skipped
            [5, 5, 5, 20],  # zero-width -> skipped
            [0, 0, float("nan"), 10],  # NaN -> skipped
            [1, 2],  # short -> skipped
        ],
        image_width=200,
        image_height=100,
    )
    assert boxes == [
        [20.0, 10.0, 80.0, 90.0],
        [0.0, 0.0, 200.0, 100.0],
        [10.0, 10.0, 50.0, 60.0],
    ]

    # Aspect-preserving resize respects max_size=1333
    assert compute_countgd_resize_size(1280, 1024, size=800, max_size=1333) == (
        800,
        1000,
    )
    h_wide, w_wide = compute_countgd_resize_size(4000, 1000, size=800, max_size=1333)
    assert w_wide <= 1333 and h_wide <= 800


def test_select_countgd_token_indices_and_real_sigmoid_scoring() -> None:
    # Text + 3 inserted exemplar '*' tokens (id 1008):
    # input_ids = [CLS, black, circle, *, *, *, ., SEP]
    input_ids = [101, 2304, 4418, 1008, 1008, 1008, 1012, 102]
    word_ids = [None, 0, 1, 2, None]  # pre-insertion word_ids (shorter than input_ids!)

    active = select_countgd_token_indices(
        text_prompt="black circle",
        word_ids=word_ids,
        input_ids=input_ids,
        has_exemplars=True,
    )
    assert active == [
        1,
        2,
        3,
        4,
        5,
    ]  # includes all 3 exemplar tokens, excludes CLS/./SEP

    # Visual-only exemplar mode (empty text prompt) selects ONLY 1008 exemplar tokens
    vo_ids = [101, COUNTGD_EXEMPLAR_TOKEN_ID, COUNTGD_EXEMPLAR_TOKEN_ID, 102]
    vo_cols = select_countgd_token_indices(
        text_prompt="",
        word_ids=[None, None],
        input_ids=vo_ids,
        has_exemplars=True,
    )
    assert vo_cols == [1, 2]

    # Case-insensitive punctuation-tolerant keyword matching
    kw_cols = select_countgd_token_indices(
        text_prompt="Black Circle.",
        word_ids=word_ids,
        input_ids=input_ids,
        keywords="circle",
        has_exemplars=True,
    )
    assert kw_cols == [2]

    with pytest.raises(ValueError, match="not found"):
        select_countgd_token_indices(
            text_prompt="black circle",
            word_ids=word_ids,
            input_ids=input_ids,
            keywords="zebra",
        )

    # Filtering preserves real sigmoid scores and sorts descending
    logits = np.array(
        [
            [0.01, 0.40, 0.35, 0.92, 0.10, 0.10, 0.01, 0.01],  # exemplar peak 0.92
            [
                0.99,
                0.05,
                0.05,
                0.05,
                0.05,
                0.05,
                0.05,
                0.99,
            ],  # special-only -> rejected!
            [0.01, 0.65, 0.50, 0.40, 0.20, 0.10, 0.01, 0.01],  # text peak 0.65
        ],
        dtype=np.float32,
    )
    boxes_cxcywh = np.array(
        [
            [0.2, 0.2, 0.2, 0.2],
            [0.5, 0.5, 0.2, 0.2],
            [0.8, 0.8, 0.2, 0.2],
        ],
        dtype=np.float32,
    )
    boxes, scores = filter_and_score_countgd_outputs(
        logits,
        boxes_cxcywh,
        image_width=100,
        image_height=100,
        token_indices=active,
        confidence_threshold=0.23,
    )
    assert boxes == [[10, 10, 30, 30], [70, 70, 90, 90]]
    assert scores == pytest.approx([0.92, 0.65], abs=1e-5)


def test_compute_tile_windows_and_offset_candidates() -> None:
    windows = compute_tile_windows(200, 100, (2, 2), overlap=0.20)
    assert len(windows) == 4
    assert windows[0][0] == 0 and windows[0][1] == 0
    assert windows[-1][2] == 200 and windows[-1][3] == 100
    # Adjacent tiles overlap cleanly
    assert windows[0][2] > windows[1][0]
    assert windows[0][3] > windows[2][1]

    shifted = offset_tile_candidates(
        [
            DetectionBoxCandidate(
                bbox=(5.0, 6.0, 15.0, 16.0), label="fly", score=0.8, source="countgd"
            )
        ],
        offset_x=90,
        offset_y=40,
    )
    assert shifted[0].bbox == (95.0, 46.0, 105.0, 56.0)

    with pytest.raises(ValueError, match="tile_grid"):
        compute_tile_windows(100, 100, (0, 2))


# ---------------------------------------------------------------------------
# 5. ObjectCounter wrapper: text-only, exemplar-reuse, visual-only, tiling,
#    multi-phrase aliases, and BertModelWarper transformers 5.x compatibility
# ---------------------------------------------------------------------------


def test_object_counter_forward_contracts_real_scores_aliases_and_tiling() -> None:
    torch = pytest.importorskip("torch")
    from annolid.detector.countgd.predict import ObjectCounter, _load_pil_rgb

    # _load_pil_rgb handles grayscale, 4-ch RGBA, and float [0, 1] arrays cleanly
    assert _load_pil_rgb(np.zeros((16, 20), dtype=np.uint8)).size == (20, 16)
    assert _load_pil_rgb(np.zeros((16, 20, 4), dtype=np.uint8)).mode == "RGB"
    assert _load_pil_rgb(np.full((16, 20, 3), 0.5, dtype=np.float32)).getpixel(
        (0, 0)
    ) == (128, 128, 128)

    recorded_calls: list[dict[str, object]] = []

    class _FakeTokenBatch(dict):
        def __init__(
            self, input_ids_row: list[int], word_ids_row: list[int | None]
        ) -> None:
            super().__init__(input_ids=torch.tensor([input_ids_row], dtype=torch.long))
            self._first = SimpleNamespace(word_ids=word_ids_row)

        def __getitem__(self, key):
            if key == 0:
                return self._first
            return super().__getitem__(key)

    class _FakeNet(torch.nn.Module):
        def forward(
            self,
            samples,
            exemplar_images,
            exemplars,
            labels,
            captions=None,
        ):
            recorded_calls.append(
                {
                    "samples": samples,
                    "exemplar_images": exemplar_images,
                    "same_tensor_obj": exemplar_images is samples,
                    "num_exemplars": int(exemplars[0].shape[0]),
                    "captions": list(captions or []),
                }
            )
            caption = (captions or [""])[0]
            if caption == "":
                # Visual-only exemplar response
                tok = _FakeTokenBatch([101, 1008, 102], [None, None])
                logits = torch.full((1, 2, 10), -5.0)
                logits[0, 0, 1] = 2.0  # sigmoid ~ 0.881
                boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.1, 0.1, 0.1, 0.1]]])
                return {"pred_logits": logits, "pred_boxes": boxes, "token": tok}

            tok = _FakeTokenBatch([101, 2000, 1012, 102], [None, 0, 1, None])
            logits = torch.full((1, 2, 10), -5.0)
            logits[0, 0, 1] = 1.5  # sigmoid ~ 0.8176
            logits[0, 1, 1] = 0.0  # sigmoid = 0.50
            boxes = torch.tensor([[[0.25, 0.25, 0.2, 0.2], [0.75, 0.75, 0.2, 0.2]]])
            return {"pred_logits": logits, "pred_boxes": boxes, "token": tok}

    oc = ObjectCounter.__new__(ObjectCounter)
    oc.device = "cpu"
    oc.model = _FakeNet()
    oc.transform = lambda pil_img, target: (
        torch.zeros((3, pil_img.height, pil_img.width), dtype=torch.float32),
        dict(target),
    )

    img = Image.new("RGB", (100, 100))

    # 1. Text-only passes exemplar_images=None and non-empty exemplars list with 0 boxes
    cands_text = oc.predict_detections(
        img, "black circle -> hole, white circle = dot", box_threshold=0.3
    )
    assert len(recorded_calls) == 2
    assert recorded_calls[0]["exemplar_images"] is None
    assert recorded_calls[0]["num_exemplars"] == 0
    assert recorded_calls[0]["captions"] == ["black circle ."]
    assert recorded_calls[1]["captions"] == ["white circle ."]
    # Real sigmoid scores preserved (not fake 1.0!) and aliases mapped cleanly
    assert any(c.label == "hole" for c in cands_text)
    assert all(0.49 <= c.score <= 0.85 for c in cands_text)
    assert all(c.source == "countgd" for c in cands_text)

    # 2. Text + same-image exemplar reuses the exact NestedTensor object (single backbone pass)
    recorded_calls.clear()
    cands_ex = oc.predict_detections(
        img,
        "black circle -> hole",
        exemplar_boxes=[[10, 10, 30, 30]],
        box_threshold=0.3,
    )
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["same_tensor_obj"] is True
    assert recorded_calls[0]["num_exemplars"] == 1
    assert len(cands_ex) == 2
    assert cands_ex[0].score > cands_ex[1].score
    assert cands_ex[0].source == "countgd_exemplar"

    # 3. Visual-only exemplar counting (empty text_prompt)
    recorded_calls.clear()
    cands_vo = oc.predict_detections(
        img, "", exemplar_boxes=[[10, 10, 30, 30]], box_threshold=0.3
    )
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["captions"] == [""]
    assert len(cands_vo) == 1
    assert cands_vo[0].label == "object"
    assert cands_vo[0].score == pytest.approx(1.0 / (1.0 + np.exp(-2.0)), abs=1e-4)

    # 4. Tiled inference deduplicates overlapping detections cleanly
    recorded_calls.clear()
    summary = oc.count_summary(
        img,
        "black circle -> hole",
        box_threshold=0.3,
        tile_grid=(2, 2),
        tile_overlap=0.15,
    )
    assert len(recorded_calls) == 4
    assert summary["total_count"] == len(summary["detections"])
    assert summary["counts_by_label"]["hole"] == summary["total_count"]

    # 5. auto_tile triggers 2x2 escalation when single-pass density hits threshold
    pass_calls = {"count": 0}

    def _dense_single_pass(tile_pil, *_a, **_kw):
        pass_calls["count"] += 1
        if pass_calls["count"] == 1:
            return (
                [[1, 1, 5, 5]] * COUNTGD_AUTO_TILE_DENSITY_THRESHOLD,
                [0.9] * COUNTGD_AUTO_TILE_DENSITY_THRESHOLD,
            )
        return ([[5, 5, 20, 20]], [0.85])

    oc._run_single_pass = _dense_single_pass  # type: ignore[method-assign]
    auto_res = oc.count_objects_with_scores(img, "fly", auto_tile=True)
    assert pass_calls["count"] == 5  # 1 dense pass + 4 tiles
    assert len(auto_res) == 4


def test_countgd_bertwarper_handles_transformers_5x_and_empty_captions() -> None:
    import importlib.util

    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    # Load bertwarper.py directly so GroundingDINO/__init__.py does not pull in
    # optional timm/Swin backbone dependencies on lean CI runners.
    bertwarper_path = (
        Path(__file__).resolve().parents[1]
        / "annolid"
        / "detector"
        / "countgd"
        / "models"
        / "GroundingDINO"
        / "bertwarper.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_annolid_test_countgd_bertwarper", bertwarper_path
    )
    assert spec is not None and spec.loader is not None
    bertwarper_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bertwarper_mod)
    BertModelWarper = bertwarper_mod.BertModelWarper
    generate_masks_with_special_tokens_and_transfer_map = (
        bertwarper_mod.generate_masks_with_special_tokens_and_transfer_map
    )

    # 1. Empty caption ([CLS], [SEP]) never crashes torch.stack([])
    empty_ids = torch.tensor([[101, 102]], dtype=torch.long)
    attn_empty, pos_empty, c2t_empty = (
        generate_masks_with_special_tokens_and_transfer_map(
            {"input_ids": empty_ids}, [101, 102, 1012, 1029], None
        )
    )
    assert attn_empty.shape == (1, 2, 2)
    assert c2t_empty[0].shape == (0, 2)
    assert pos_empty.dtype == torch.long

    # 2. Multi-row batch resets previous_col between rows
    batch_ids = torch.tensor(
        [[101, 10, 11, 1012, 102], [101, 20, 1012, 21, 102]],
        dtype=torch.long,
    )
    attn, pos_ids, c2t = generate_masks_with_special_tokens_and_transfer_map(
        {"input_ids": batch_ids}, [101, 102, 1012, 1029], None
    )
    assert attn.shape == (2, 5, 5)
    assert bool(attn[1, 1, 2]) is True
    assert pos_ids[1, 1:3].tolist() == [0, 1]
    assert len(c2t) == 2 and c2t[1].shape == (1, 5)

    # 2. BertModelWarper works with a transformers-5.x-like BertModel (no get_extended_attention_mask)
    seen_mask_shapes: list[tuple[int, ...]] = []

    class _FakeEmbeddings(torch.nn.Module):
        def forward(
            self,
            input_ids=None,
            token_type_ids=None,
            position_ids=None,
            inputs_embeds=None,
            cache_length: int = 0,
        ):
            _ = (token_type_ids, position_ids, inputs_embeds, cache_length)
            bs, seq = input_ids.shape
            return torch.ones((bs, seq, 8), dtype=torch.float32)

    class _FakeEncoderOut:
        def __init__(self, x):
            self.last_hidden_state = x

        def __getitem__(self, idx):
            return self.last_hidden_state if idx == 0 else None

    class _FakeEncoder5x(torch.nn.Module):
        def forward(
            self,
            hidden_states,
            attention_mask=None,
            encoder_hidden_states=None,
            encoder_attention_mask=None,
            use_cache=None,
        ):
            _ = (encoder_hidden_states, encoder_attention_mask, use_cache)
            seen_mask_shapes.append(tuple(attention_mask.shape))
            return _FakeEncoderOut(hidden_states * 2.0)

    fake_bert = SimpleNamespace(
        config=SimpleNamespace(is_decoder=False, return_dict=True, num_hidden_layers=2),
        embeddings=_FakeEmbeddings(),
        encoder=_FakeEncoder5x(),
        pooler=None,
    )
    wrapper = BertModelWarper(fake_bert)
    out = wrapper(
        input_ids=torch.tensor([[101, 2000, 1012, 102]]),
        attention_mask=torch.ones((1, 4, 4), dtype=torch.bool),
        position_ids=torch.tensor([[0, 0, 1, 0]]),
    )
    assert out.last_hidden_state.shape == (1, 4, 8)
    assert seen_mask_shapes == [(1, 1, 4, 4)]


# ---------------------------------------------------------------------------
# 6. GUI Canvas real-score preservation, error surfacing, multi-exemplar,
#    Model Zoo parity, and runtime capability
# ---------------------------------------------------------------------------


def test_canvas_preserves_countgd_real_scores_and_surfaces_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy import QtGui, QtWidgets
    from annolid.gui.widgets.canvas import Canvas

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    class _ScoredFakeCounter:
        def predict_detections(self, _pil_img, text_prompt=None, **_kwargs):
            _ = text_prompt
            return [
                DetectionBoxCandidate(
                    bbox=(10.0, 10.0, 40.0, 40.0),
                    label="ignored_raw_label",
                    score=0.94,
                    source="countgd",
                )
            ]

    class _LowerScoreFakeGD:
        def predict_detections(self, _img, _prompt, **_kwargs):
            return [
                DetectionBoxCandidate(
                    bbox=(11.0, 11.0, 41.0, 41.0),
                    label="Pellet",
                    score=0.60,
                    source="grounding_dino",
                )
            ]

    fake_cgd_mod = types.ModuleType("annolid.detector.countgd.predict")
    fake_cgd_mod.ObjectCounter = _ScoredFakeCounter  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "annolid.detector.countgd.predict", fake_cgd_mod)

    canvas = Canvas()
    try:
        image = QtGui.QImage(100, 100, QtGui.QImage.Format_RGB32)
        image.fill(QtGui.QColor(30, 30, 30))
        canvas.loadPixmap(QtGui.QPixmap.fromImage(image), clear_shapes=False)
        canvas._ai_model_rect = _LowerScoreFakeGD()

        res = canvas.compute_text_prompt_shapes(
            np.zeros((100, 100, 3), dtype=np.uint8),
            "round pellet -> Pellet",
            use_countgd=True,
            output_mode="rectangle",
        )
        assert len(res.shapes) == 1
        # Real CountGD score (0.94) beat GroundingDINO's 0.60 in NMS!
        assert res.shapes[0].other_data["source"] == "countgd"
        assert float(res.shapes[0].other_data["detector_score"]) == pytest.approx(0.94)
        assert res.shapes[0].label == "Pellet_0"

        # Actionable warning surfaced when CountGD fails on exemplar run
        class _BrokenCounter:
            def __init__(self):
                raise ImportError("No module named 'timm'")

        canvas._countgd_counter = None
        fake_cgd_mod.ObjectCounter = _BrokenCounter  # type: ignore[attr-defined]
        err_res = canvas.compute_text_prompt_shapes(
            np.zeros((100, 100, 3), dtype=np.uint8),
            "pellet",
            exemplar_boxes=[[10, 10, 30, 30]],
            output_mode="rectangle",
        )
        assert err_res.shapes == []
        assert err_res.warning_title == "CountGD unavailable"
        assert "timm" in str(err_res.warning_message)
    finally:
        canvas.close()


def test_model_zoo_and_capabilities_countgd_parity() -> None:
    from annolid.infrastructure.capabilities import CAPABILITIES, check_capability
    from annolid.services import model_zoo

    entries = {entry.id: entry for entry in model_zoo.load_builtin_catalog()}
    assert "countgd_dense_counting" in entries
    cgd = entries["countgd_dense_counting"]
    art = cgd.artifacts[0]
    assert art.md5 == COUNTGD_CHECKPOINT_MD5
    assert (
        "annolid/detector/countgd/checkpoint_best_regular.pth"
        in art.relative_search_paths
    )
    assert (
        "annolid/detector/countgd/checkpoints/checkpoint_best_regular.pth"
        in art.relative_search_paths
    )

    assert model_zoo._infer_backend_and_task(Path("checkpoint_best_regular.pth")) == (
        "countgd",
        "object_detection",
    )

    assert "countgd" in CAPABILITIES
    status_ok = check_capability("countgd", find_spec=lambda _n: object())
    assert status_ok.available is True
    assert set(CAPABILITIES["countgd"].import_names) == {
        "torch",
        "torchvision",
        "transformers",
        "timm",
    }


def test_canvas_finalise_collects_selected_same_label_exemplars_for_countgd() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy import QtCore, QtGui, QtWidgets
    from annolid.gui.shape import Shape
    from annolid.gui.widgets.canvas import Canvas
    from annolid.gui.widgets.text_prompt import AiRectangleWidget

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    captured: list[tuple[str, list[Shape]]] = []

    class _HostWindow(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.aiRectangle = AiRectangleWidget()
            self.aiRectangle.set_use_countgd(True)
            self.canvas = Canvas(parent=self)

        def _start_exemplar_countgd_async(
            self, prompt: str, rectangle_shapes: list[Shape]
        ) -> bool:
            captured.append((prompt, list(rectangle_shapes)))
            return True

    host = _HostWindow()
    try:
        image = QtGui.QImage(100, 100, QtGui.QImage.Format_RGB32)
        image.fill(QtGui.QColor(40, 40, 40))
        host.canvas.loadPixmap(QtGui.QPixmap.fromImage(image), clear_shapes=False)

        prior_same = Shape(label="pellet", shape_type="rectangle")
        prior_same.addPoint(QtCore.QPointF(5, 5))
        prior_same.addPoint(QtCore.QPointF(20, 20))
        prior_other = Shape(label="mouse", shape_type="rectangle")
        prior_other.addPoint(QtCore.QPointF(60, 60))
        prior_other.addPoint(QtCore.QPointF(90, 90))
        host.canvas.shapes = [prior_same, prior_other]
        host.canvas.selectedShapes = [prior_same, prior_other]

        new_rect = Shape(label="pellet", shape_type="rectangle")
        new_rect.addPoint(QtCore.QPointF(30, 30))
        new_rect.addPoint(QtCore.QPointF(45, 45))
        host.canvas.createMode = "rectangle"
        host.canvas.current = new_rect
        host.canvas.finalise()

        assert len(captured) == 1
        assert captured[0][0] == "pellet"
        # Includes newly drawn rectangle + selected same-label rectangle, excludes different label
        assert captured[0][1] == [new_rect, prior_same]
    finally:
        host.canvas.close()
        host.aiRectangle.close()
        host.close()


def test_countgd_config_rejects_cyclic_base_and_tiled_preserves_exemplars(
    tmp_path: Path,
) -> None:
    from annolid.detector.countgd.predict import ObjectCounter

    a = tmp_path / "a.py"
    b = tmp_path / "b.py"
    a.write_text("_base_ = 'b.py'\nval = 1\n", encoding="utf-8")
    b.write_text("_base_ = 'a.py'\nval = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Cyclic CountGD _base_"):
        load_countgd_config(a)

    oc = ObjectCounter.__new__(ObjectCounter)
    oc.model = object()
    oc.transform = object()
    seen: list[tuple[tuple[int, int], tuple[int, int] | None, float | None]] = []

    def _fake_single_pass(
        crop_pil,
        _prompt,
        *,
        exemplar_pil=None,
        exemplar_boxes=None,
        **_kw,
    ):
        _ = exemplar_boxes
        seen.append((crop_pil.size, exemplar_pil.size if exemplar_pil else None, None))
        return ([[2, 2, 12, 12]], [0.9])

    oc._run_single_pass = _fake_single_pass  # type: ignore[method-assign]
    full_img = Image.new("RGB", (200, 100))
    cands = oc.predict_detections_tiled(
        full_img,
        "pellet",
        tile_grid=(1, 2),
        tile_overlap=0.1,
        exemplar_boxes=[[10, 10, 30, 30]],
        nms_iou_threshold=0.75,
    )
    assert len(seen) == 2
    assert all(crop_sz[0] < 200 and ex_sz == (200, 100) for crop_sz, ex_sz, _ in seen)
    assert len(cands) == 2
