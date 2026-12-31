"""Stateless builder for Canvas's flat, icon-first context menu."""

from __future__ import annotations

from qtpy import QtWidgets


def _add_existing_action(
    menu: QtWidgets.QMenu,
    canvas,
    act: QtWidgets.QAction | None,
    *,
    icon_filename: str | None = None,
    fallback_standard: QtWidgets.QStyle.StandardPixmap | None = None,
) -> bool:
    if act is not None:
        canvas._ensure_action_icon(
            act,
            icon_filename=icon_filename,
            fallback_standard=fallback_standard,
        )
        menu.addAction(act)
        return True
    return False


def _add_draw_mode_action(
    menu: QtWidgets.QMenu,
    canvas,
    main_window,
    mode: str,
    *,
    source_action: QtWidgets.QAction | None = None,
    text: str | None = None,
    edit: bool = False,
    icon_filename: str | None = None,
    fallback_standard: QtWidgets.QStyle.StandardPixmap | None = None,
) -> bool:
    if source_action is None and text is None:
        return False
    action = QtWidgets.QAction(text or source_action.text(), menu)
    if source_action is not None:
        action.setEnabled(source_action.isEnabled())
        action.setToolTip(source_action.toolTip())
        if not source_action.icon().isNull():
            action.setIcon(source_action.icon())
    canvas._ensure_action_icon(
        action,
        icon_filename=icon_filename,
        fallback_standard=fallback_standard,
    )

    def _trigger():
        canvas.cancelCurrentDrawing(clear_sam_mask=True)
        if hasattr(main_window, "toggleDrawMode"):
            main_window.toggleDrawMode(
                bool(edit),
                createMode="polygon" if edit else mode,
            )

    action.triggered.connect(_trigger)
    menu.addAction(action)
    return True


def _add_right_drag_actions(menu: QtWidgets.QMenu, canvas) -> None:
    """Append Copy Here / Move Here entries when right-drag shadow copies exist."""
    if not (
        getattr(canvas, "selectedShapesCopy", None)
        and getattr(canvas, "selectedShapes", None)
    ):
        return

    has_locked = any(s.is_locked() for s in canvas.selectedShapes)
    copy_here = QtWidgets.QAction(
        canvas._icon("duplicate_polygons.svg"),
        "Copy Here",
        menu,
    )
    canvas._ensure_action_icon(
        copy_here, fallback_standard=QtWidgets.QStyle.SP_FileDialogNewFolder
    )
    copy_here.triggered.connect(lambda: canvas.completeRightDragMove(copy=True))
    menu.addAction(copy_here)

    move_here = QtWidgets.QAction(
        canvas._icon("edit_polygons.svg"),
        "Move Here",
        menu,
    )
    canvas._ensure_action_icon(
        move_here, fallback_standard=QtWidgets.QStyle.SP_ArrowForward
    )
    move_here.setEnabled(not has_locked)
    move_here.triggered.connect(lambda: canvas.completeRightDragMove(copy=False))
    menu.addAction(move_here)
    menu.addSeparator()


def _add_draw_mode_sections(
    menu: QtWidgets.QMenu, canvas, main_window, actions
) -> None:
    """Append flat edit, geometric draw, and AI draw mode entries."""
    if actions is None:
        return

    _add_draw_mode_action(
        menu,
        canvas,
        main_window,
        "polygon",
        source_action=getattr(actions, "editMode", None),
        edit=True,
        icon_filename="edit_polygons.svg",
    )
    menu.addSeparator()
    for mode, attr, icon_filename, fallback in (
        ("polygon", "createMode", "create_polygons.svg", None),
        (
            "rectangle",
            "createRectangleMode",
            None,
            QtWidgets.QStyle.SP_FileDialogDetailedView,
        ),
        (
            "oriented_rectangle",
            "createOrientedRectangleMode",
            None,
            QtWidgets.QStyle.SP_FileDialogDetailedView,
        ),
        ("circle", "createCircleMode", None, QtWidgets.QStyle.SP_BrowserReload),
        ("circle_3p", "createCircle3PMode", None, QtWidgets.QStyle.SP_BrowserReload),
        ("line", "createLineMode", None, QtWidgets.QStyle.SP_ArrowRight),
        ("point", "createPointMode", None, QtWidgets.QStyle.SP_DialogApplyButton),
        (
            "linestrip",
            "createLineStripMode",
            None,
            QtWidgets.QStyle.SP_MediaSeekForward,
        ),
    ):
        _add_draw_mode_action(
            menu,
            canvas,
            main_window,
            mode,
            source_action=getattr(actions, attr, None),
            icon_filename=icon_filename,
            fallback_standard=fallback,
        )
    menu.addSeparator()
    for mode, attr, text, icon_filename, fallback in (
        ("ai_polygon", "createAiPolygonMode", "AI Polygon", "ai_polygons.svg", None),
        ("ai_mask", "createAiMaskMode", "AI Mask", "ai_polygons.svg", None),
        (
            "grounding_sam",
            "createGroundingSAMMode",
            "Grounding SAM",
            None,
            QtWidgets.QStyle.SP_ComputerIcon,
        ),
    ):
        _add_draw_mode_action(
            menu,
            canvas,
            main_window,
            mode,
            source_action=getattr(actions, attr, None),
            text=text,
            icon_filename=icon_filename,
            fallback_standard=fallback,
        )


def _add_sam3_session_actions(menu: QtWidgets.QMenu, canvas, main_window) -> None:
    """Append SAM3 session reset/close/remove actions when supported by main_window."""
    if not (
        hasattr(main_window, "reset_sam3_session")
        or hasattr(main_window, "remove_sam3_object")
        or hasattr(main_window, "close_sam3_session")
    ):
        return

    menu.addSeparator()
    for method_name, icon_name, label, fallback in (
        (
            "reset_sam3_session",
            "undo.svg",
            "Reset SAM3 Session",
            QtWidgets.QStyle.SP_BrowserReload,
        ),
        (
            "close_sam3_session",
            "close.svg",
            "Close SAM3 Session",
            QtWidgets.QStyle.SP_DialogCloseButton,
        ),
        (
            "remove_sam3_object",
            "delete_polygons.svg",
            "Remove SAM3 Object...",
            QtWidgets.QStyle.SP_TrashIcon,
        ),
    ):
        if hasattr(main_window, method_name):
            act = QtWidgets.QAction(canvas._icon(icon_name), label, menu)
            if act.icon().isNull():
                act.setIcon(canvas.style().standardIcon(fallback))
            act.triggered.connect(
                lambda _checked=False, name=method_name: getattr(main_window, name)()
            )
            menu.addAction(act)


def _add_pose_point_actions(
    menu: QtWidgets.QMenu, canvas, main_window, selected_shapes: list
) -> None:
    """Append pose/keypoint actions when at least one point shape is selected."""
    first_pt = next(
        (
            s
            for s in selected_shapes
            if str(getattr(s, "shape_type", "")).lower() == "point"
        ),
        None,
    )
    if first_pt is None:
        return

    menu.addSeparator()
    if hasattr(canvas, "selectPoseInstanceShapes"):
        select_inst_action = QtWidgets.QAction("Select Whole Pose Instance", menu)
        canvas._ensure_action_icon(
            select_inst_action,
            icon_filename="edit_polygons.svg",
            fallback_standard=QtWidgets.QStyle.SP_FileDialogContentsView,
        )
        select_inst_action.triggered.connect(
            lambda: canvas.selectPoseInstanceShapes(first_pt)
        )
        menu.addAction(select_inst_action)

    if hasattr(canvas, "transformSelectedPoseShapes"):
        for label_txt, kwargs, fallback_icon in (
            (
                "Rotate Pose Left (-15°)",
                {"angle_deg": -15.0},
                QtWidgets.QStyle.SP_ArrowLeft,
            ),
            (
                "Rotate Pose Right (+15°)",
                {"angle_deg": 15.0},
                QtWidgets.QStyle.SP_ArrowRight,
            ),
            ("Scale Pose Up (+10%)", {"scale": 1.10}, QtWidgets.QStyle.SP_ArrowUp),
            ("Scale Pose Down (-10%)", {"scale": 0.90}, QtWidgets.QStyle.SP_ArrowDown),
        ):
            act = QtWidgets.QAction(label_txt, menu)
            canvas._ensure_action_icon(act, fallback_standard=fallback_icon)
            act.triggered.connect(
                lambda _checked=False, kw=kwargs: (
                    canvas.selectPoseInstanceShapes(first_pt)
                    if len(canvas.selectedShapes) <= 1
                    else None,
                    canvas.transformSelectedPoseShapes(**kw),
                )
            )
            menu.addAction(act)

    _add_existing_action(
        menu,
        canvas,
        getattr(main_window, "toggle_keypoint_visibility_action", None),
        fallback_standard=QtWidgets.QStyle.SP_DialogApplyButton,
    )
    _add_existing_action(
        menu,
        canvas,
        getattr(main_window, "mark_keypoint_visible_action", None),
        fallback_standard=QtWidgets.QStyle.SP_DialogYesButton,
    )
    _add_existing_action(
        menu,
        canvas,
        getattr(main_window, "mark_keypoint_occluded_action", None),
        fallback_standard=QtWidgets.QStyle.SP_DialogNoButton,
    )

    if hasattr(main_window, "mergePoseInstances"):
        from annolid.gui.pose_instance_merge import group_pose_instance_shapes

        pose_groups = group_pose_instance_shapes(
            list(getattr(canvas, "shapes", ()) or ()),
            pose_schema=getattr(canvas, "_pose_schema", None),
        )
        first_pt_id = id(first_pt)
        survivor_group = next(
            (g for g in pose_groups if any(id(s) == first_pt_id for s in g.shapes)),
            None,
        )
        if survivor_group is not None and len(pose_groups) >= 2:
            merge_sub = QtWidgets.QMenu("Merge Pose Instance With", menu)
            for other_group in pose_groups:
                if other_group.bucket_key == survivor_group.bucket_key:
                    continue
                act = QtWidgets.QAction(other_group.display_name, merge_sub)
                act.triggered.connect(
                    lambda _checked=False,
                    sk=survivor_group.bucket_key,
                    dk=other_group.bucket_key: main_window.mergePoseInstances(
                        survivor_key=sk,
                        donor_key=dk,
                        interactive=False,
                    )
                )
                merge_sub.addAction(act)
            menu.addMenu(merge_sub)

    if hasattr(main_window, "open_pose_workbench"):
        swap_pose_action = QtWidgets.QAction("Swap Pose Instances Forward…", menu)
        canvas._ensure_action_icon(
            swap_pose_action,
            icon_filename="next_frame.svg",
            fallback_standard=QtWidgets.QStyle.SP_BrowserReload,
        )
        swap_pose_action.triggered.connect(
            lambda: main_window.open_pose_workbench(initial_tab="video")
        )
        menu.addAction(swap_pose_action)


def _add_shape_operations_section(
    menu: QtWidgets.QMenu, canvas, main_window, actions
) -> None:
    """Append selection, clipboard, polygon editing, and 3D reconstruction actions."""
    active_editor = getattr(main_window, "_active_shape_editor", None)
    editor = active_editor() if callable(active_editor) else None
    tiled_editor = getattr(main_window, "large_image_view", None)
    selected_shapes = list(canvas.selectedShapes or [])
    if not selected_shapes and tiled_editor is not None:
        selected_shapes = list(getattr(tiled_editor, "selectedShapes", []) or [])
    can_start_adjoining = bool(
        getattr(editor, "canStartAdjoiningPolygon", lambda: False)()
    ) or bool(getattr(tiled_editor, "canStartAdjoiningPolygon", lambda: False)())
    can_start_boundary_reshape = bool(
        getattr(editor, "canStartSharedBoundaryReshape", lambda: False)()
    ) or bool(getattr(tiled_editor, "canStartSharedBoundaryReshape", lambda: False)())
    can_infer_page_polygons = bool(
        getattr(main_window, "canInferCurrentLargeImagePagePolygons", lambda: False)()
    )
    has_clipboard = bool(getattr(main_window, "_copied_shapes", None))

    if not (
        selected_shapes
        or has_clipboard
        or can_start_adjoining
        or can_start_boundary_reshape
        or can_infer_page_polygons
    ):
        return

    menu.addSeparator()
    if can_infer_page_polygons:
        _add_existing_action(
            menu,
            canvas,
            getattr(actions, "inferPagePolygons", None),
            icon_filename="duplicate_polygons.svg",
        )
    if selected_shapes:
        if actions is not None:
            _add_existing_action(
                menu,
                canvas,
                getattr(actions, "editLabel", None),
                icon_filename="edit_polygons.svg",
            )
            lock_action = getattr(actions, "toggleLockShapes", None)
            if lock_action is not None:
                all_locked = all(s.is_locked() for s in selected_shapes)
                lock_action.setText("Unlock Shape" if all_locked else "Lock Shape")
                _add_existing_action(
                    menu,
                    canvas,
                    lock_action,
                    fallback_standard=QtWidgets.QStyle.SP_DialogApplyButton,
                )
            _add_existing_action(
                menu,
                canvas,
                getattr(actions, "fitSelection", None),
                icon_filename="fit_window.svg",
            )
        propagate_action = QtWidgets.QAction(
            canvas._icon("next_frame.svg"),
            "Propagate Selected Shape",
            menu,
        )
        propagate_action.triggered.connect(
            lambda: canvas.propagateSelectedShapeFromCanvas()
        )
        menu.addAction(propagate_action)
        if len(selected_shapes) == 2:
            switch_labels_action = QtWidgets.QAction(
                canvas._icon("edit_polygons.svg"),
                "Switch Selected Shape Labels",
                menu,
            )
            switch_labels_action.triggered.connect(
                lambda: canvas.switchSelectedShapeLabelsFromCanvas()
            )
            menu.addAction(switch_labels_action)
        _add_pose_point_actions(menu, canvas, main_window, selected_shapes)

    if actions is not None:
        if selected_shapes:
            _add_existing_action(
                menu,
                canvas,
                getattr(actions, "copyShapes", None),
                icon_filename="duplicate_polygons.svg",
            )
        if has_clipboard:
            _add_existing_action(
                menu,
                canvas,
                getattr(actions, "pasteShapes", None),
                icon_filename="duplicate_polygons.svg",
            )
        if selected_shapes:
            _add_existing_action(
                menu,
                canvas,
                getattr(actions, "duplicateShapes", None),
                icon_filename="duplicate_polygons.svg",
            )
        merge_action = getattr(actions, "mergeShapes", None)
        if merge_action is not None and len(selected_shapes) >= 2:
            merge_action.setEnabled(
                bool(getattr(main_window, "canMergeSelectedShapes", lambda: False)())
            )
            _add_existing_action(
                menu, canvas, merge_action, icon_filename="edit_polygons.svg"
            )
        adjoining_action = getattr(actions, "startAdjoiningPolygon", None)
        if adjoining_action is not None and can_start_adjoining:
            adjoining_action.setEnabled(True)
            _add_existing_action(
                menu, canvas, adjoining_action, icon_filename="duplicate_polygons.svg"
            )
        collapse_action = getattr(actions, "collapsePolygons", None)
        if collapse_action is not None and selected_shapes:
            collapse_action.setEnabled(
                bool(
                    getattr(main_window, "canCollapseSelectedPolygons", lambda: False)()
                )
            )
            _add_existing_action(
                menu, canvas, collapse_action, icon_filename="delete_polygons.svg"
            )
        restore_action = getattr(actions, "restorePolygons", None)
        if restore_action is not None and selected_shapes:
            restore_action.setEnabled(
                bool(
                    getattr(main_window, "canRestoreSelectedPolygons", lambda: False)()
                )
            )
            _add_existing_action(menu, canvas, restore_action, icon_filename="undo.svg")
        if can_start_boundary_reshape:
            boundary_reshape_action = QtWidgets.QAction(
                canvas._icon("edit_polygons.svg"),
                "Reshape Shared Boundary",
                menu,
            )
            if boundary_reshape_action.icon().isNull():
                boundary_reshape_action.setIcon(
                    canvas.style().standardIcon(QtWidgets.QStyle.SP_DialogApplyButton)
                )

            def _trigger_boundary_reshape():
                starter = getattr(main_window, "startSharedBoundaryReshape", None)
                if callable(starter):
                    starter()

            boundary_reshape_action.triggered.connect(_trigger_boundary_reshape)
            menu.addAction(boundary_reshape_action)
        if selected_shapes:
            _add_existing_action(
                menu,
                canvas,
                getattr(actions, "deleteShapes", None),
                icon_filename="delete_polygons.svg",
            )

    if selected_shapes and hasattr(main_window, "open_mouse_body_part_studio"):
        first_poly = next(
            (
                s
                for s in selected_shapes
                if str(getattr(s, "shape_type", "")).lower()
                in {"polygon", "mask", "rectangle"}
            ),
            None,
        )
        if first_poly is not None:
            mouse_bp_action = QtWidgets.QAction(
                canvas._icon("reconstruct_3d.svg"),
                "Estimate Mouse Body Parts (3D Atlas / MorphNet)…",
                menu,
            )
            if mouse_bp_action.icon().isNull():
                mouse_bp_action.setIcon(
                    canvas.style().standardIcon(QtWidgets.QStyle.SP_ComputerIcon)
                )
            inst_label = str(getattr(first_poly, "label", "") or "").strip() or None
            mouse_bp_action.triggered.connect(
                lambda _checked=False,
                lbl=inst_label: main_window.open_mouse_body_part_studio(
                    selected_instance=lbl,
                    auto_preview=True,
                )
            )
            menu.addAction(mouse_bp_action)

    if selected_shapes and hasattr(main_window, "run_sam3d_reconstruction"):
        sam3d_action = QtWidgets.QAction(
            canvas._icon("reconstruct_3d.svg"),
            "Reconstruct 3D (SAM 3D)",
            menu,
        )
        if sam3d_action.icon().isNull():
            sam3d_action.setIcon(
                canvas.style().standardIcon(QtWidgets.QStyle.SP_ComputerIcon)
            )
        sam3d_action.triggered.connect(lambda: main_window.run_sam3d_reconstruction())
        menu.addAction(sam3d_action)


def _add_video_frame_edit_actions(menu: QtWidgets.QMenu, canvas, main_window) -> None:
    """Append canvas video-frame editing actions powered by ByteDance/DreamLite2."""
    if not hasattr(main_window, "openImageEditing"):
        return
    has_pixmap = bool(
        getattr(canvas, "pixmap", None) is not None and not canvas.pixmap.isNull()
    )
    if not has_pixmap:
        return

    menu.addSeparator()
    has_selected = bool(getattr(canvas, "selectedShapes", None))
    has_mask = bool(
        callable(getattr(canvas, "hasEditMask", None)) and canvas.hasEditMask()
    )
    if has_selected or has_mask:
        edit_label = "Inpaint Selected Region (DreamLite2)…"
        initial_mode = "inpaint"
    else:
        edit_label = "Edit Frame in Canvas (DreamLite2)…"
        initial_mode = "image_to_image"

    edit_action = QtWidgets.QAction(
        canvas._icon("image_editing.svg"),
        edit_label,
        menu,
    )
    canvas._ensure_action_icon(
        edit_action,
        icon_filename="image_editing.svg",
        fallback_standard=QtWidgets.QStyle.SP_FileDialogContentsView,
    )
    edit_action.triggered.connect(
        lambda _checked=False, mode=initial_mode: main_window.openImageEditing(
            initial_mode=mode
        )
    )
    menu.addAction(edit_action)

    if callable(getattr(canvas, "setEditMaskTool", None)):
        mask_active = bool(
            callable(getattr(canvas, "isEditMaskModeActive", None))
            and canvas.isEditMaskModeActive()
        )
        brush_action = QtWidgets.QAction(
            "Stop Edit Mask Brush" if mask_active else "Paint Edit Mask on Frame",
            menu,
        )
        canvas._ensure_action_icon(
            brush_action,
            fallback_standard=QtWidgets.QStyle.SP_DialogApplyButton,
        )
        if mask_active:
            brush_action.triggered.connect(lambda: canvas.setEditMaskTool(None))
        else:
            brush_action.triggered.connect(
                lambda: main_window.openImageEditing(
                    initial_mode="inpaint", enable_mask_brush=True
                )
            )
        menu.addAction(brush_action)

        if has_mask and callable(getattr(canvas, "clearEditMask", None)):
            clear_mask_action = QtWidgets.QAction("Clear Painted Edit Mask", menu)
            clear_mask_action.triggered.connect(lambda: canvas.clearEditMask())
            menu.addAction(clear_mask_action)

    has_edit_fn = getattr(main_window, "has_edited_video_frame", None)
    revert_fn = getattr(main_window, "revert_canvas_frame_edit", None)
    if callable(has_edit_fn) and callable(revert_fn) and has_edit_fn():
        revert_action = QtWidgets.QAction("Revert Frame to Original", menu)
        canvas._ensure_action_icon(
            revert_action,
            fallback_standard=QtWidgets.QStyle.SP_BrowserReload,
        )
        revert_action.triggered.connect(lambda: revert_fn())
        menu.addAction(revert_action)


def _add_negative_frame_action(menu: QtWidgets.QMenu, canvas, main_window) -> None:
    """Append negative-frame toggle action when supported by main_window."""
    if not hasattr(main_window, "toggleNegativeFrame"):
        return
    menu.addSeparator()
    is_neg = bool(getattr(canvas, "isNegativeFrame", lambda: False)())
    neg_action = QtWidgets.QAction(
        "Unmark Negative (Background) Frame"
        if is_neg
        else "Mark as Negative (Background) Frame",
        menu,
    )
    canvas._ensure_action_icon(
        neg_action, fallback_standard=QtWidgets.QStyle.SP_DialogCancelButton
    )
    neg_action.triggered.connect(lambda: main_window.toggleNegativeFrame())
    menu.addAction(neg_action)


def build_canvas_context_menu(canvas, main_window) -> QtWidgets.QMenu:
    """Build a flat, icon-first context menu for drawing and shape actions."""
    menu = QtWidgets.QMenu(canvas)
    menu.setToolTipsVisible(True)
    actions = getattr(main_window, "actions", None)
    _add_right_drag_actions(menu, canvas)
    _add_draw_mode_sections(menu, canvas, main_window, actions)
    _add_sam3_session_actions(menu, canvas, main_window)
    _add_shape_operations_section(menu, canvas, main_window, actions)
    _add_video_frame_edit_actions(menu, canvas, main_window)
    _add_negative_frame_action(menu, canvas, main_window)
    return menu
