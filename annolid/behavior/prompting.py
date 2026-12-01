"""
Prompt builders and helper utilities for Qwen-style behavior descriptions.
"""

from __future__ import annotations

from typing import List, Optional, Sequence
from pathlib import Path
import textwrap

from annolid.behavior.labeling_skill import behavior_labeling_prompt_guidance
from annolid.behavior.labels import normalize_behavior_label_list
from annolid.utils.atomic_io import atomic_write_text

_PROMPT_DIR = Path.home() / ".annolid"
_PROMPT_FILE = _PROMPT_DIR / "behavior_prompt_template.txt"


DEFAULT_BEHAVIOR_PROMPT_TEMPLATE = textwrap.dedent(
    """
    You are an animal behavior observer.
    {segment_sentence}
    {view_guidance}
    {roi_guidance}
    Report only observable facts about the {subject_term}—pose, locomotion, grooming, posture, limb or appendage contact, and visible body-part movements.
    Mention whether it is stationary or moving and describe the pace qualitatively (slow, moderate, rapid) if motion is visible.
    Note head or body orientation and visible activities; do not invent species-specific body parts that are not visible.
    Keep the description focused on the {subject_term}; do not mention the arena, cameras, or lighting.
    {facts_guidance}
    {length_guidance}
    """
).strip()

DEFAULT_BEHAVIOR_CLASSIFICATION_PROMPT_TEMPLATE = textwrap.dedent(
    """
    You are an animal behavior observer.
    {segment_sentence}
    {view_guidance}
    {roi_guidance}
    Report only observable facts about the {subject_term}—pose, locomotion, grooming, posture, limb or appendage contact, and visible body-part movements.
    Mention whether it is stationary or moving and describe the pace qualitatively (slow, moderate, rapid) if motion is visible.
    Note head or body orientation and visible activities; do not invent species-specific body parts that are not visible.
    Keep the description focused on the {subject_term}; do not mention the arena, cameras, or lighting.
    Avoid referencing the arena, camera, or environment. Do not speculate about intent or emotion.
    Write 2–4 sentences that are concise but detailed.

    Classify behavior using exactly one label from the defined behavior list:
    {behavior_list}

    If none of the listed behaviors are clearly visible, use label "no_behavior".
    Do not force a sparse behavior label onto still, walking, resting, or unclear frames unless the listed behavior is directly visible.

    Return strict JSON only (no prose or markdown) with this schema:
    {{"label":"<one label from list or no_behavior>","confidence":0.0,"description":"2-4 sentence observable description","sub_events":{{"slap_in_face":0,"run_away":0,"fight_initiation":0}}}}
    If sub-events are not visible/relevant, set "sub_events" to {{}}.
    """
).strip()


def _prompt_file_path() -> Path:
    return _PROMPT_FILE


def load_user_behavior_prompt_template() -> Optional[str]:
    path = _prompt_file_path()
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    stripped = text.strip()
    return stripped or None


def save_user_behavior_prompt_template(text: str) -> None:
    path = _prompt_file_path()
    atomic_write_text(path, text.strip() + "\n", encoding="utf-8")


def reset_user_behavior_prompt_template() -> None:
    path = _prompt_file_path()
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def get_effective_behavior_prompt_template() -> str:
    return load_user_behavior_prompt_template() or DEFAULT_BEHAVIOR_PROMPT_TEMPLATE


def build_mouse_behavior_json_prompt(
    *,
    use_velocity_qualitative: bool = True,
    multi_view: bool = False,
    include_roi_notes: bool = False,
) -> str:
    """
    Construct a strict instruction prompt for producing behavior JSON.
    """

    qualitative_velocity = (
        "Refer to any supplied velocity only qualitatively (very low, low, moderate, high)"
        " and never repeat numeric values."
        if use_velocity_qualitative
        else "Use the supplied information as-is without rewriting numeric values."
    )

    view_language = (
        "You receive synchronized multi-view images of the same moment."
        " Fuse observations across all views before describing the pose or motion."
        if multi_view
        else "Base the description on the provided image."
    )

    roi_language = (
        "Additional crops may focus on head, forelimbs, hind limbs, or tail;"
        " use them to refine contact and orientation details."
        if include_roi_notes
        else ""
    )

    prompt_lines: List[str] = [
        "You analyze frames of a single mouse inside a behavior arena.",
        view_language,
        roi_language,
        qualitative_velocity,
        "Describe only the animal. Avoid references to the arena, cameras, or lighting.",
        "State observable facts. If a body part is obscured or blurred, say it is 'unclear due to occlusion/blur'.",
        "Do not speculate about motivations, emotions, or future behavior.",
        "Respond with a valid JSON object only. Do not add prose outside the JSON.",
        "Required keys: Overall, Head, Limb, Torso, Others, Keywords.",
        "Use complete sentences for each key except Keywords.",
        "Keywords must be a single comma-separated string summarizing the observations.",
        "For motion, specify if the mouse is stationary or moving, and describe pace qualitatively.",
        "Head: orientation relative to body or ground, visible activities (sniffing, grooming, looking).",
        "Limb: note contact or lift for forepaws and hind paws, tail posture.",
        "Torso: outline spine curvature and whether chest/abdomen/hip contact the ground.",
        "Others: any additional factual behavior details (e.g., whisker position, body elongation).",
        "Do not mention missing speed direction; velocity is magnitude only.",
        "Never introduce new keys or numerical speed values.",
    ]

    prompt = "\n".join(line for line in prompt_lines if line)
    prompt += "\nReturn JSON with the fields in the order: Overall, Head, Limb, Torso, Others, Keywords."
    return prompt


def format_behavior_context_block(
    *,
    video_description: Optional[str] = None,
    instance_count: Optional[int] = None,
    experiment_context: Optional[str] = None,
    behavior_definitions: Optional[str] = None,
    focus_points: Optional[str] = None,
    include_guidance_footer: bool = True,
) -> str:
    """Format optional structured observation context shared across behavior prompts."""
    lines: List[str] = []
    video_desc = str(video_description or "").strip()
    if video_desc:
        lines.append(f"Video context: {video_desc}")
    if instance_count is not None:
        try:
            count = int(instance_count)
        except Exception:
            count = 0
        if count > 0:
            lines.append(
                f"Track {count} instance(s) and keep individuals distinct when possible."
            )
    exp_ctx = str(experiment_context or "").strip()
    if exp_ctx:
        lines.append(f"Experiment context: {exp_ctx}")
    beh_defs = str(behavior_definitions or "").strip()
    if beh_defs:
        lines.append("Behavior definitions to apply:")
        lines.append(beh_defs)
    focus = str(focus_points or "").strip()
    if focus:
        lines.append(f"Focus specifically on: {focus}")
    if not lines:
        return ""
    if include_guidance_footer:
        lines.extend(
            [
                "When possible, identify initiator/responder and transitions between behaviors.",
                "If an observation is uncertain due to occlusion or blur, state that uncertainty explicitly.",
            ]
        )
    return "\n".join(lines)


def build_behavior_narrative_prompt(
    *,
    segment_label: Optional[str] = None,
    multi_view: bool = False,
    include_roi_notes: bool = False,
    subject_term: str = "animal",
    video_description: Optional[str] = None,
    instance_count: Optional[int] = None,
    experiment_context: Optional[str] = None,
    behavior_definitions: Optional[str] = None,
    focus_points: Optional[str] = None,
) -> str:
    """
    Prompt for a prose-style behavior description saved as caption text.
    """

    view_text = (
        "You receive synchronized multi-view images of the same timepoint; fuse the evidence."
        if multi_view
        else "Base your description on the provided image."
    )
    roi_text = (
        "Cropped views may highlight head, paws, or tail. Use them to refine details."
        if include_roi_notes
        else ""
    )
    subject = _normalize_subject_term(subject_term)
    segment_text = build_segment_observation_sentence(
        segment_label,
        subject_term=subject,
    )

    facts_guidance = "Avoid referencing the arena, camera, or environment. Do not speculate about intent or emotion."
    length_guidance = "Write 2–4 sentences that are concise but detailed."
    context = {
        "segment_sentence": segment_text,
        "segment_label": segment_label or "this moment",
        "view_guidance": view_text,
        "roi_guidance": roi_text,
        "subject_term": subject,
        "facts_guidance": facts_guidance,
        "length_guidance": length_guidance,
    }
    template = get_effective_behavior_prompt_template()
    try:
        rendered = template.format_map(context)
    except KeyError:
        rendered = template
    prompt_lines = [line for line in rendered.splitlines() if line.strip()]
    context_block = format_behavior_context_block(
        video_description=video_description,
        instance_count=instance_count,
        experiment_context=experiment_context,
        behavior_definitions=behavior_definitions,
        focus_points=focus_points,
    )
    if context_block:
        prompt_lines.append(context_block)
    return "\n".join(prompt_lines)


def build_behavior_timeline_batch_prompt(
    timestamps: Sequence[str],
    *,
    base_prompt: Optional[str] = None,
    subject_term: str = "animal",
) -> str:
    """Build a batch prompt asking for one observable line per sampled timestamp."""
    subject = _normalize_subject_term(subject_term)
    guidance = str(base_prompt or "").strip()
    if not guidance:
        guidance = build_behavior_narrative_prompt(
            segment_label=None,
            subject_term=subject,
        )
    lines = [
        "You are an animal behavior observer.",
        "You will receive images sampled from a video at specific timestamps, in the same order as the list below.",
        f"For each timestamp, write EXACTLY one line describing only observable {subject} behavior at that moment.",
        "Output format: HH:MM:SS: <description>",
        "Do not add headings, numbering, markdown, or blank lines.",
        "",
        "Timestamps (in order):",
        *[f"- {ts}" for ts in timestamps],
        "",
        "Guidance to follow for each line:",
        guidance,
    ]
    return "\n".join(line for line in lines if line)


def build_behavior_classification_prompt(
    *,
    behavior_labels: Sequence[str],
    segment_label: Optional[str] = None,
    multi_view: bool = False,
    include_roi_notes: bool = False,
    subject_term: str = "animal",
    video_description: Optional[str] = None,
    instance_count: Optional[int] = None,
    experiment_context: Optional[str] = None,
    behavior_definitions: Optional[str] = None,
    focus_points: Optional[str] = None,
) -> str:
    """
    Prompt for behavior classification with an observation-first narrative.
    """

    normalized_labels = normalize_behavior_label_list(behavior_labels)

    if normalized_labels:
        behavior_list = "\n".join(f"- {label}" for label in normalized_labels)
    else:
        behavior_list = "- unknown"

    view_text = (
        "You receive synchronized multi-view images of the same timepoint; fuse the evidence."
        if multi_view
        else "Base your description on the provided image."
    )
    roi_text = (
        "Cropped views may highlight head, paws, or tail. Use them to refine details."
        if include_roi_notes
        else ""
    )
    subject = _normalize_subject_term(subject_term)
    segment_text = build_segment_observation_sentence(
        segment_label,
        subject_term=subject,
    )
    context = {
        "segment_sentence": segment_text,
        "view_guidance": view_text,
        "roi_guidance": roi_text,
        "subject_term": subject,
        "behavior_list": behavior_list,
    }
    template = DEFAULT_BEHAVIOR_CLASSIFICATION_PROMPT_TEMPLATE
    try:
        rendered = template.format_map(context)
    except KeyError:
        rendered = template
    prompt_lines = [line for line in rendered.splitlines() if line.strip()]

    context_block = format_behavior_context_block(
        video_description=video_description,
        instance_count=instance_count,
        experiment_context=experiment_context,
        behavior_definitions=behavior_definitions,
        focus_points=focus_points,
    )
    if context_block:
        prompt_lines.extend(context_block.splitlines())
    skill_guidance = behavior_labeling_prompt_guidance()
    if skill_guidance:
        prompt_lines.extend(["Behavior labeling skill rules:", skill_guidance])

    return "\n".join(prompt_lines)


def _normalize_subject_term(subject_term: Optional[str]) -> str:
    subject = str(subject_term or "").strip()
    return subject or "animal"


def build_segment_observation_sentence(
    segment_label: Optional[str],
    *,
    subject_term: str = "animal",
) -> str:
    """Return consistent per-segment observation wording for behavior prompts."""
    label = str(segment_label or "").strip()
    subject = _normalize_subject_term(subject_term)
    if label:
        return (
            f"Describe what the {subject} is doing during {label}. "
            "Use only the visual evidence from this one segment."
        )
    return f"Describe what the {subject} is doing at this moment."


def qwen_messages(images: Sequence[str], text: str) -> List[dict]:
    """
    Build a single-message payload compatible with Qwen/Ollama chat APIs.
    """

    image_list = [img for img in images if isinstance(img, str) and img]
    message: dict = {"role": "user", "content": text}
    if image_list:
        message["images"] = list(image_list)
    return [message]
