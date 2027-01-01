"""Infrastructure-layer package namespace."""

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "get_agent_config_path": "annolid.infrastructure.agent_config",
    "get_agent_workspace_path": "annolid.infrastructure.agent_workspace",
    "AnnotationStore": "annolid.infrastructure.persistence",
    "AnnotationStoreError": "annolid.infrastructure.persistence",
    "AnnotationStoreWriteSession": "annolid.infrastructure.persistence",
    "atomic_write_json": "annolid.infrastructure.persistence",
    "atomic_write_text": "annolid.infrastructure.persistence",
    "EmbeddingGemma2OnnxAdapter": "annolid.infrastructure.external_apis",
    "EmbeddingGemma2OnnxConfig": "annolid.infrastructure.external_apis",
    "GoogleOAuthHelper": "annolid.infrastructure.google_auth",
    "LLMChatAdapter": "annolid.infrastructure.external_apis",
    "Qwen3EmbeddingAdapter": "annolid.infrastructure.external_apis",
    "configure_ultralytics_cache": "annolid.infrastructure.model_downloads",
    "construct_filename": "annolid.infrastructure.filesystem",
    "ensure_provider_env": "annolid.infrastructure.external_apis",
    "ensure_ultralytics_asset_cached": "annolid.infrastructure.model_downloads",
    "find_manual_labeled_json_files": "annolid.infrastructure.filesystem",
    "find_most_recent_file": "annolid.infrastructure.filesystem",
    "format_environment_report": "annolid.infrastructure.environment_check",
    "get_cache_root": "annolid.infrastructure.model_downloads",
    "load_agent_config": "annolid.infrastructure.agent_config",
    "get_frame_number_from_json": "annolid.infrastructure.filesystem",
    "iter_dual_source_frame_paths": "annolid.infrastructure.filesystem",
    "iter_dual_source_frame_records": "annolid.infrastructure.filesystem",
    "load_labelme_json": "annolid.infrastructure.persistence",
    "run_runtime_environment_checks": "annolid.infrastructure.environment_check",
    "save_agent_config": "annolid.infrastructure.agent_config",
    "resolve_llm_config": "annolid.infrastructure.external_apis",
    "resolve_weight_path": "annolid.infrastructure.model_downloads",
    "sanitize_qt_plugin_env": "annolid.infrastructure.runtime",
    "BehaviorAgentStoreAdapter": "annolid.infrastructure.artifact_store",
    "DEFAULT_SANDBOX_CONTAINER_IMAGE": "annolid.infrastructure.docker_runtime",
    "DockerRuntimeStatus": "annolid.infrastructure.docker_runtime",
    "DockerSandboxPolicy": "annolid.infrastructure.docker_runtime",
    "SandboxExecutionError": "annolid.infrastructure.sandbox",
    "async_probe_docker_runtime": "annolid.infrastructure.docker_runtime",
    "execute_generated_analysis": "annolid.infrastructure.sandbox",
    "is_digest_pinned_container_image": "annolid.infrastructure.docker_runtime",
    "probe_docker_runtime": "annolid.infrastructure.docker_runtime",
}

__all__ = [
    "AnnotationStore",
    "AnnotationStoreError",
    "AnnotationStoreWriteSession",
    "BehaviorAgentStoreAdapter",
    "DEFAULT_SANDBOX_CONTAINER_IMAGE",
    "DockerRuntimeStatus",
    "DockerSandboxPolicy",
    "EmbeddingGemma2OnnxAdapter",
    "EmbeddingGemma2OnnxConfig",
    "GoogleOAuthHelper",
    "LLMChatAdapter",
    "Qwen3EmbeddingAdapter",
    "SandboxExecutionError",
    "async_probe_docker_runtime",
    "atomic_write_json",
    "atomic_write_text",
    "configure_ultralytics_cache",
    "construct_filename",
    "ensure_provider_env",
    "ensure_ultralytics_asset_cached",
    "execute_generated_analysis",
    "find_manual_labeled_json_files",
    "find_most_recent_file",
    "format_environment_report",
    "get_agent_config_path",
    "get_agent_workspace_path",
    "get_cache_root",
    "get_frame_number_from_json",
    "is_digest_pinned_container_image",
    "iter_dual_source_frame_paths",
    "iter_dual_source_frame_records",
    "load_agent_config",
    "load_labelme_json",
    "probe_docker_runtime",
    "resolve_llm_config",
    "resolve_weight_path",
    "run_runtime_environment_checks",
    "sanitize_qt_plugin_env",
    "save_agent_config",
]


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name)
    return getattr(module, name)
