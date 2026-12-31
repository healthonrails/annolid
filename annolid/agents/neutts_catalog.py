"""Voice catalog, model classification, and 9-language detection for NeuTTS.

Contains pure stdlib helpers (zero heavy ML/audio imports) so lean GUI installs,
settings dialogs, CLI listing commands, and voice synthesis all share a single
source of truth for https://github.com/neuphonic/neutts voices and languages.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

NEUTTS_REPO_URL = "https://github.com/neuphonic/neutts"
NEUTTS_INSTALL_HINT = "pip install neutts"
NEUTTS_SAMPLES_BASE_URL = (
    "https://raw.githubusercontent.com/neuphonic/neutts/main/samples"
)

SAMPLE_RATE = 24000
DEFAULT_MODEL = "neutts-mini"
DEFAULT_CODEC_REPO = "neuphonic/neucodec"
DEFAULT_DEVICE = "auto"
DEFAULT_SPEAKER = ""
DEFAULT_EMOTION = "neutral"

SUGGESTED_MODELS: tuple[str, ...] = (
    "neutts-mini",
    "neutts-2e",
    "neuphonic/neutts-nano-q4-gguf",
    "neuphonic/neutts-nano-q8-gguf",
    "neuphonic/neutts-air-q4-gguf",
    "neuphonic/neutts-air-q8-gguf",
    "neuphonic/neutts-nano",
    "neuphonic/neutts-air",
)

SUGGESTED_CODECS: tuple[str, ...] = (
    "neuphonic/neucodec",
    "neuphonic/distill-neucodec",
    "neuphonic/neucodec-onnx-decoder",
)

SUGGESTED_DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda", "mps")

LANGUAGE_NAMES: Dict[str, str] = {
    "en": "English",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
}

MINI_SUPPORTED_LANGUAGES: frozenset[str] = frozenset(LANGUAGE_NAMES.keys())

EXPRESSIVE_EMOTIONS: tuple[str, ...] = (
    "neutral",
    "happy",
    "sad",
    "angry",
    "surprised",
    "fearful",
    "disgusted",
)


@dataclass(frozen=True)
class NeuTTSVoiceInfo:
    """Metadata describing a selectable NeuTTS voice across all model families."""

    id: str
    name: str
    language: str
    gender: str
    accent: str = ""
    family: str = "mini"
    source: str = "builtin"
    downloaded: bool = False
    local_path: str = ""
    ref_text: str = ""

    @property
    def language_name(self) -> str:
        return LANGUAGE_NAMES.get(self.language, self.language.upper() or "Any")

    def display_label(self) -> str:
        parts = [self.name]
        meta: list[str] = [self.language_name]
        if self.gender:
            meta.append(self.gender)
        if self.accent:
            meta.append(self.accent)
        label = f"{parts[0]} — {', '.join(meta)}"
        if self.source == "custom":
            label += " [cached clone]"
        elif self.downloaded:
            label += " [ready]"
        return label

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "language": self.language,
            "language_name": self.language_name,
            "gender": self.gender,
            "accent": self.accent,
            "family": self.family,
            "source": self.source,
            "downloaded": bool(self.downloaded),
            "local_path": self.local_path,
        }


# Built-in stock voices shipped in neuphonic/neutts VOICES.md / voices.json.
MINI_VOICE_CATALOG: tuple[NeuTTSVoiceInfo, ...] = (
    NeuTTSVoiceInfo("arthur", "Arthur", "en", "Male", "British", family="mini"),
    NeuTTSVoiceInfo("nora", "Nora", "en", "Female", "American", family="mini"),
    NeuTTSVoiceInfo("camille", "Camille", "fr", "Female", "", family="mini"),
    NeuTTSVoiceInfo("louis", "Louis", "fr", "Male", "", family="mini"),
    NeuTTSVoiceInfo("elise", "Elise", "fr", "Female", "", family="mini"),
    NeuTTSVoiceInfo("jonas", "Jonas", "de", "Male", "", family="mini"),
    NeuTTSVoiceInfo("lena", "Lena", "de", "Female", "", family="mini"),
    NeuTTSVoiceInfo("javier", "Javier", "es", "Male", "", family="mini"),
    NeuTTSVoiceInfo("valeria", "Valeria", "es", "Female", "", family="mini"),
    NeuTTSVoiceInfo("giulia", "Giulia", "it", "Female", "", family="mini"),
    NeuTTSVoiceInfo("luca", "Luca", "it", "Male", "", family="mini"),
    NeuTTSVoiceInfo("rafael", "Rafael", "pt", "Male", "", family="mini"),
    NeuTTSVoiceInfo("sofia", "Sofia", "pt", "Female", "", family="mini"),
    NeuTTSVoiceInfo("haruka", "Haruka", "ja", "Female", "", family="mini"),
    NeuTTSVoiceInfo("ren", "Ren", "ja", "Male", "", family="mini"),
    NeuTTSVoiceInfo("minji", "Minji", "ko", "Female", "", family="mini"),
    NeuTTSVoiceInfo("junho", "Junho", "ko", "Male", "", family="mini"),
    NeuTTSVoiceInfo("wei", "Wei", "zh", "Male", "", family="mini"),
    NeuTTSVoiceInfo("lin", "Lin", "zh", "Female", "", family="mini"),
    NeuTTSVoiceInfo("jun", "Jun", "zh", "Male", "", family="mini"),
)

EXPRESSIVE_VOICE_CATALOG: tuple[NeuTTSVoiceInfo, ...] = (
    NeuTTSVoiceInfo("emily", "Emily", "en", "Female", "Expressive", family="2e"),
    NeuTTSVoiceInfo("paul", "Paul", "en", "Male", "Expressive", family="2e"),
    NeuTTSVoiceInfo("sophie", "Sophie", "en", "Female", "Expressive", family="2e"),
    NeuTTSVoiceInfo("steven", "Steven", "en", "Male", "Expressive", family="2e"),
)

BACKBONE_SAMPLE_VOICES: tuple[NeuTTSVoiceInfo, ...] = (
    NeuTTSVoiceInfo(
        "dave",
        "Dave",
        "en",
        "Male",
        "British sample",
        family="backbone",
        source="sample",
    ),
    NeuTTSVoiceInfo(
        "jo", "Jo", "en", "Female", "English sample", family="backbone", source="sample"
    ),
    NeuTTSVoiceInfo(
        "greta",
        "Greta",
        "de",
        "Female",
        "German sample",
        family="backbone",
        source="sample",
    ),
    NeuTTSVoiceInfo(
        "juliette",
        "Juliette",
        "fr",
        "Female",
        "French sample",
        family="backbone",
        source="sample",
    ),
    NeuTTSVoiceInfo(
        "mateo",
        "Mateo",
        "es",
        "Male",
        "Spanish sample",
        family="backbone",
        source="sample",
    ),
)

MINI_DEFAULT_SPEAKERS: tuple[str, ...] = ("", *(v.id for v in MINI_VOICE_CATALOG))
EXPRESSIVE_SPEAKERS: tuple[str, ...] = tuple(v.id for v in EXPRESSIVE_VOICE_CATALOG)

_MINI_DEFAULT_BY_LANG: Dict[str, str] = {}
for _voice in MINI_VOICE_CATALOG:
    _MINI_DEFAULT_BY_LANG.setdefault(_voice.language, _voice.id)

_MINI_LANG_BY_SPEAKER: Dict[str, str] = {v.id: v.language for v in MINI_VOICE_CATALOG}
_SAMPLE_BY_ID: Dict[str, NeuTTSVoiceInfo] = {v.id: v for v in BACKBONE_SAMPLE_VOICES}
_SAMPLE_DEFAULT_BY_LANG: Dict[str, str] = {}
for _sample in BACKBONE_SAMPLE_VOICES:
    _SAMPLE_DEFAULT_BY_LANG.setdefault(_sample.language, _sample.id)

# ---------------------------------------------------------------------------
# Fast zero-dependency 9-language detector (en/fr/de/es/it/pt/ja/ko/zh)
# ---------------------------------------------------------------------------

_HIRAGANA_KATAKANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u31f0-\u31ff]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]")
_CJK_IDEOGRAPH_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_LATIN_WORD_RE = re.compile(r"[a-zA-Z\u00c0-\u024f']+")

_LATIN_STOPWORDS: Dict[str, frozenset[str]] = {
    "en": frozenset(
        {
            "the",
            "and",
            "that",
            "with",
            "from",
            "this",
            "have",
            "are",
            "for",
            "not",
            "you",
            "your",
            "was",
            "were",
            "been",
            "which",
            "their",
            "there",
            "about",
            "would",
            "could",
            "should",
            "into",
            "onto",
            "these",
            "those",
            "where",
            "when",
            "what",
            "hello",
            "welcome",
            "tracking",
            "between",
            "through",
            "using",
            "will",
            "can",
            "here",
            "they",
            "they're",
            "it's",
            "don't",
            "doesn't",
            "is",
            "of",
            "to",
            "it",
            "at",
            "by",
            "be",
            "we",
            "our",
            "now",
            "let",
            "see",
            "how",
            "why",
            "one",
            "two",
            "three",
            "step",
            "click",
            "open",
            "run",
            "use",
            "uses",
            "shows",
            "each",
            "every",
            "over",
            "under",
            "first",
            "next",
            "then",
            "also",
            "just",
            "more",
            "only",
            "all",
            "out",
            "without",
            "while",
            "straight",
            "directly",
        }
    ),
    "fr": frozenset(
        {
            "les",
            "des",
            "une",
            "dans",
            "avec",
            "pour",
            "est",
            "sont",
            "nous",
            "vous",
            "mais",
            "comme",
            "plus",
            "tout",
            "cette",
            "chez",
            "aussi",
            "être",
            "avoir",
            "fait",
            "très",
            "où",
            "bonjour",
            "merci",
            "sur",
            "aux",
            "elle",
            "ils",
            "elles",
            "qui",
            "que",
            "pas",
            "peut",
            "tous",
            "c'est",
            "d'un",
            "d'une",
            "l'on",
            "le",
            "du",
            "au",
            "ce",
            "ces",
            "notre",
            "votre",
            "leur",
            "leurs",
            "dont",
            "sans",
        }
    ),
    "de": frozenset(
        {
            "der",
            "die",
            "das",
            "dem",
            "den",
            "diesem",
            "dieser",
            "dieses",
            "diesen",
            "zum",
            "zur",
            "vom",
            "bei",
            "und",
            "is" + "t",  # German stopword
            "nicht",
            "mit",
            "für",
            "auf",
            "ein",
            "eine",
            "einer",
            "einen",
            "einem",
            "sind",
            "wird",
            "werden",
            "auch",
            "sich",
            "aus",
            "aber",
            "od" + "er",  # German stopword
            "nach",
            "über",
            "durch",
            "kann",
            "haben",
            "wir",
            "ihr",
            "si" + "e",  # German stopword
            "ich",
            "hallo",
            "danke",
            "bitte",
            "sehr",
            "wenn",
            "dann",
            "noch",
            "nur",
        }
    ),
    "es": frozenset(
        {
            "los",
            "las",
            "una",
            "unos",
            "unas",
            "por",
            "para",
            "con",
            "del",
            "que",
            "como",
            "pero",
            "más",
            "muy",
            "está",
            "están",
            "este",
            "esta",
            "estos",
            "estas",
            "sobre",
            "también",
            "puede",
            "desde",
            "hasta",
            "entre",
            "todo",
            "todos",
            "hola",
            "gracias",
            "buenos",
            "días",
            "donde",
            "dónde",
            "cuando",
            "cuándo",
            "porque",
            "aquí",
        }
    ),
    "pt": frozenset(
        {
            "não",
            "você",
            "vocês",
            "para",
            "com",
            "uma",
            "umas",
            "uns",
            "dos",
            "das",
            "pelo",
            "pela",
            "pelos",
            "pelas",
            "mais",
            "muito",
            "está",
            "estão",
            "isso",
            "isto",
            "também",
            "como",
            "sobre",
            "entre",
            "pode",
            "podem",
            "tudo",
            "todos",
            "olá",
            "obrigado",
            "obrigada",
            "então",
            "porque",
            "quando",
            "onde",
            "ainda",
            "apenas",
            "aqui",
        }
    ),
    "it": frozenset(
        {
            "gli",
            "della",
            "delle",
            "degli",
            "dello",
            "nella",
            "nelle",
            "negli",
            "nello",
            "sono",
            "perché",
            "questo",
            "questa",
            "questi",
            "queste",
            "anche",
            "come",
            "tutto",
            "tutti",
            "molto",
            "può",
            "dove",
            "quando",
            "sempre",
            "ciao",
            "grazie",
            "buongiorno",
            "essere",
            "avere",
            "fatto",
            "dalla",
            "dalle",
            "alla",
            "al" + "le",  # Italian stopword
            "sulla",
            "che",
            "per",
            "con",
            "non",
        }
    ),
}

# Distinctive diacritics/punctuation per Latin language: (chars, weight_per_hit)
_DIACRITIC_HINTS: tuple[tuple[str, str, float], ...] = (
    ("de", "ß", 3.5),
    ("de", "äöüÄÖÜ", 1.8),
    ("es", "ñÑ¿¡", 3.5),
    ("es", "áíóúÁÍÓÚ", 0.45),
    ("pt", "ãõÃÕ", 3.5),
    ("pt", "çÇ", 0.9),
    ("pt", "êâôÊÂÔ", 0.7),
    ("fr", "œŒæÆ", 3.0),
    ("fr", "çÇ", 0.9),
    ("fr", "éèêëàùûîïÉÈÊËÀÙÛÎÏ", 0.55),
    ("it", "àèéìòùÀÈÉÌÒÙ", 0.35),
)


def classify_model_family(model: str) -> str:
    """Classify a NeuTTS model identifier into ``'mini'``, ``'2e'``, or ``'backbone'``."""
    raw = str(model or "").strip().lower()
    if (
        not raw
        or raw in {"mini", "neutts-mini", "neutts-mini-1"}
        or "neutts-mini" in raw
    ):
        return "mini"
    if raw in {"2e", "neutts-2e"} or "neutts-2e" in raw:
        return "2e"
    return "backbone"


def required_capability_for_model(model: str) -> str:
    """Return the Annolid runtime capability name required for ``model``."""
    raw = str(model or "").strip().lower()
    if classify_model_family(raw) == "backbone" and "gguf" in raw:
        return "neutts_gguf"
    return "neutts"


def normalize_neutts_language(lang: str) -> Optional[str]:
    """Normalize an Annolid language tag (e.g. ``en-us``, ``pt-br``, ``zh-cn``) to a NeuTTS 2-letter code."""
    raw = str(lang or "").strip().lower().replace("_", "-")
    if not raw or raw == "auto":
        return None
    primary = raw.split("-", 1)[0]
    if primary in MINI_SUPPORTED_LANGUAGES:
        return primary
    return None


def detect_neutts_language(
    text: str, *, fallback_lang: str = "en"
) -> Tuple[str, float]:
    """Detect the NeuTTS language code for ``text`` across all 9 NeuTTS Mini languages.

    Uses zero external dependencies: script inspection for Japanese (``ja``),
    Korean (``ko``), and Chinese (``zh``), followed by diacritic and function-word
    scoring for English (``en``), French (``fr``), German (``de``), Spanish (``es``),
    Portuguese (``pt``), and Italian (``it``).
    """
    fallback = normalize_neutts_language(fallback_lang) or "en"
    raw = str(text or "").strip()
    if not raw:
        return fallback, 0.0

    kana_hits = len(_HIRAGANA_KATAKANA_RE.findall(raw))
    hangul_hits = len(_HANGUL_RE.findall(raw))
    cjk_hits = len(_CJK_IDEOGRAPH_RE.findall(raw))

    if kana_hits >= 1 and kana_hits + cjk_hits >= max(2, hangul_hits):
        return "ja", 0.99
    if hangul_hits >= 1 and hangul_hits >= cjk_hits:
        return "ko", 0.99
    if cjk_hits >= 2:
        return "zh", 0.95

    raw_words = _LATIN_WORD_RE.findall(raw)
    words = [w.lower() for w in raw_words]
    if not words:
        return fallback, 0.0

    scores: Dict[str, float] = {
        code: 0.0 for code in ("en", "fr", "de", "es", "pt", "it")
    }
    stopword_hits: Dict[str, int] = {
        code: 0 for code in ("en", "fr", "de", "es", "pt", "it")
    }

    for word in words:
        for code, vocab in _LATIN_STOPWORDS.items():
            if word in vocab:
                scores[code] += 1.4
                stopword_hits[code] += 1
        # Catch common elided French/Italian prefixes ("l'animal", "d'un", "dell'acqua"),
        # while ignoring English possessives/plurals ("d's", "s's", "l's").
        if "'" in word:
            prefix, suffix = word.split("'", 1)
            if suffix and suffix != "s":
                if prefix in {"l", "d", "j", "c", "qu", "n", "s"}:
                    scores["fr"] += 0.65
                if prefix in {"dell", "nell", "all", "sull", "un"}:
                    scores["it"] += 0.9

    # Ignore diacritics inside capitalized proper nouns (e.g. "Schrödinger's
    # equation", "Poincaré map", "Bézier curve") ONLY when the text already has
    # English stopword support and zero stopword support for the diacritic
    # language, so German capitalized nouns ("Größe", "Änderungen") and
    # sentence-initial accented words ("Écoutez") are preserved.
    non_proper_text = " ".join(
        w for w in raw_words if not (w[0].isupper() and w[1:].islower())
    )
    for code, chars, weight in _DIACRITIC_HINTS:
        scan_text = (
            non_proper_text
            if (stopword_hits["en"] > 0 and stopword_hits[code] == 0)
            else raw
        )
        hits = sum(scan_text.count(ch) for ch in chars)
        if hits:
            # Cap standalone diacritic score without stopword support so
            # loanwords alone ("café", "naïve") do not overpower fallback.
            boost = min(hits, 6) * weight
            if stopword_hits[code] == 0 and code != fallback:
                boost = min(boost, 1.2)
            scores[code] += boost

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_lang, best_score = ranked[0]
    runner_up_score = ranked[1][1] if len(ranked) > 1 else 0.0

    # Require enough positive evidence so ambiguous 1-word strings keep fallback.
    if best_score < 1.35:
        return fallback, 0.0
    margin = best_score - runner_up_score
    if margin < 0.35 and best_lang != fallback:
        return fallback, 0.35

    confidence = min(0.98, 0.55 + 0.1 * min(best_score, 4.0) + 0.05 * min(margin, 2.0))
    return best_lang, round(confidence, 3)


def default_speaker_for_language(lang: str, *, model: str = DEFAULT_MODEL) -> str:
    """Return the default stock voice ID for ``lang`` and ``model``."""
    family = classify_model_family(model)
    code = normalize_neutts_language(lang) or "en"
    if family == "2e":
        return EXPRESSIVE_SPEAKERS[0]
    if family == "backbone":
        return _SAMPLE_DEFAULT_BY_LANG.get(code, "dave")
    return _MINI_DEFAULT_BY_LANG.get(code, "arthur")


def speaker_language(speaker: str, *, model: str = DEFAULT_MODEL) -> Optional[str]:
    """Return the native language code of a built-in speaker if known."""
    key = str(speaker or "").strip().lower()
    if not key:
        return None
    family = classify_model_family(model)
    if family == "2e":
        return "en" if key in EXPRESSIVE_SPEAKERS else None
    if family == "backbone":
        sample = _SAMPLE_BY_ID.get(key)
        return sample.language if sample is not None else None
    return _MINI_LANG_BY_SPEAKER.get(key)


def resolve_neutts_language_and_speaker(
    text: str,
    *,
    model: str = DEFAULT_MODEL,
    lang: str = "en-us",
    speaker: str = "",
    auto_detect_language: bool = True,
    has_custom_ref: bool = False,
) -> Tuple[str, str, bool]:
    """Resolve ``(language_code, speaker_id, was_auto_detected)`` for an utterance.

    When ``auto_detect_language`` is enabled (or ``lang`` is ``""`` / ``"auto"``),
    automatically detects the text's language across NeuTTS's 9 supported languages
    and matches an appropriate stock speaker whenever the user left speaker on Auto
    or selected a built-in stock speaker from a different language.
    """
    family = classify_model_family(model)
    explicit_lang = normalize_neutts_language(lang)
    fallback_lang = explicit_lang or "en"

    if family == "2e":
        chosen_speaker = str(speaker or "").strip().lower()
        if chosen_speaker not in EXPRESSIVE_SPEAKERS:
            chosen_speaker = EXPRESSIVE_SPEAKERS[0]
        return "en", chosen_speaker, False

    should_detect = bool(auto_detect_language) or str(lang or "").strip().lower() in {
        "",
        "auto",
    }
    was_detected = False
    if should_detect:
        detected_lang, conf = detect_neutts_language(text, fallback_lang=fallback_lang)
        resolved_lang = detected_lang
        was_detected = conf >= 0.55
    else:
        resolved_lang = fallback_lang

    chosen_speaker = str(speaker or "").strip()
    if chosen_speaker.lower() == "auto":
        chosen_speaker = ""

    if family == "mini" and not has_custom_ref:
        if not chosen_speaker:
            chosen_speaker = default_speaker_for_language(resolved_lang, model=model)
        else:
            spk_lang = speaker_language(chosen_speaker, model=model)
            if spk_lang is not None and spk_lang != resolved_lang and should_detect:
                chosen_speaker = default_speaker_for_language(
                    resolved_lang, model=model
                )

    return resolved_lang, chosen_speaker, was_detected


def _has_hf_cached_repo(repo_substring: str) -> bool:
    """Heuristically check if a Hugging Face repo snapshot exists in the local cache."""
    import os

    cache_roots: list[Path] = []
    hf_hub_cache = os.getenv("HF_HUB_CACHE", "").strip()
    if hf_hub_cache:
        cache_roots.append(Path(hf_hub_cache).expanduser())
    hf_home = os.getenv("HF_HOME", "").strip()
    if hf_home:
        cache_roots.append(Path(hf_home).expanduser() / "hub")
    cache_roots.append(Path.home() / ".cache" / "huggingface" / "hub")

    needle = repo_substring.lower().replace("/", "--")
    for root in cache_roots:
        if not root.is_dir():
            continue
        try:
            for entry in root.iterdir():
                if needle in entry.name.lower() and (entry / "snapshots").is_dir():
                    if any((entry / "snapshots").iterdir()):
                        return True
        except OSError:
            continue
    return False


def _discover_package_mini_voices() -> List[NeuTTSVoiceInfo]:
    """Read dynamic ``voices.json`` from an installed ``neutts`` package when present."""
    try:
        spec = importlib.util.find_spec("neutts")
    except (ImportError, ModuleNotFoundError, ValueError):
        return []
    if spec is None or not spec.submodule_search_locations:
        return []
    found: List[NeuTTSVoiceInfo] = []
    for loc in spec.submodule_search_locations:
        voices_json = Path(loc) / "voices" / "voices.json"
        if not voices_json.is_file():
            continue
        try:
            raw = json.loads(voices_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        entries = raw.items() if isinstance(raw, dict) else []
        for voice_id, meta in entries:
            if not isinstance(meta, dict):
                continue
            if "replaced_by" in meta:
                continue
            vid = str(voice_id).strip().lower()
            if not vid:
                continue
            lang = normalize_neutts_language(str(meta.get("language", "en"))) or "en"
            mtv_file = Path(loc) / "voices" / f"{vid}.mtv"
            found.append(
                NeuTTSVoiceInfo(
                    id=vid,
                    name=str(meta.get("name") or vid.capitalize()),
                    language=lang,
                    gender=str(meta.get("gender", "") or "").capitalize(),
                    accent=str(meta.get("accent", "") or ""),
                    family="mini",
                    source="builtin",
                    downloaded=mtv_file.is_file(),
                    local_path=str(mtv_file) if mtv_file.is_file() else "",
                    ref_text=str(meta.get("transcript") or meta.get("text") or ""),
                )
            )
    return found


def discover_installed_voices(
    model: str = DEFAULT_MODEL,
    *,
    language: str = "",
    voice_cache_dir: Optional[Path] = None,
) -> List[NeuTTSVoiceInfo]:
    """Return selectable NeuTTS voices for ``model`` (optionally filtered by ``language``)."""
    family = classify_model_family(model)
    lang_filter = normalize_neutts_language(language)

    voices_by_id: Dict[str, NeuTTSVoiceInfo] = {}

    if family == "mini":
        mini_cached = _has_hf_cached_repo("neuphonic/neutts-mini")
        for item in MINI_VOICE_CATALOG:
            voices_by_id[item.id] = NeuTTSVoiceInfo(
                id=item.id,
                name=item.name,
                language=item.language,
                gender=item.gender,
                accent=item.accent,
                family=item.family,
                source=item.source,
                downloaded=mini_cached,
            )
        for pkg_voice in _discover_package_mini_voices():
            prev = voices_by_id.get(pkg_voice.id)
            voices_by_id[pkg_voice.id] = NeuTTSVoiceInfo(
                id=pkg_voice.id,
                name=prev.name if prev else pkg_voice.name,
                language=prev.language if prev else pkg_voice.language,
                gender=(prev.gender if prev and prev.gender else pkg_voice.gender),
                accent=(prev.accent if prev and prev.accent else pkg_voice.accent),
                family="mini",
                source="builtin",
                downloaded=bool(pkg_voice.downloaded or mini_cached),
                local_path=pkg_voice.local_path,
                ref_text=pkg_voice.ref_text,
            )
        if voice_cache_dir is not None and voice_cache_dir.is_dir():
            for mtv in sorted(voice_cache_dir.glob("*.mtv")):
                stem = mtv.stem
                if stem.startswith("annolid_clone_"):
                    continue
                voices_by_id[stem] = NeuTTSVoiceInfo(
                    id=stem,
                    name=stem,
                    language="en",
                    gender="",
                    accent="",
                    family="mini",
                    source="custom",
                    downloaded=True,
                    local_path=str(mtv),
                )
    elif family == "2e":
        cached_2e = _has_hf_cached_repo("neuphonic/neutts-2e")
        for item in EXPRESSIVE_VOICE_CATALOG:
            voices_by_id[item.id] = NeuTTSVoiceInfo(
                id=item.id,
                name=item.name,
                language=item.language,
                gender=item.gender,
                accent=item.accent,
                family=item.family,
                source=item.source,
                downloaded=cached_2e,
            )
    else:
        samples_dir = (
            voice_cache_dir / "samples" if voice_cache_dir is not None else None
        )
        for item in BACKBONE_SAMPLE_VOICES:
            wav_path = samples_dir / f"{item.id}.wav" if samples_dir else None
            txt_path = samples_dir / f"{item.id}.txt" if samples_dir else None
            is_local = bool(wav_path is not None and wav_path.is_file())
            ref_txt = ""
            if txt_path is not None and txt_path.is_file():
                try:
                    ref_txt = txt_path.read_text(encoding="utf-8").strip()
                except OSError:
                    ref_txt = ""
            voices_by_id[item.id] = NeuTTSVoiceInfo(
                id=item.id,
                name=item.name,
                language=item.language,
                gender=item.gender,
                accent=item.accent,
                family="backbone",
                source="sample",
                downloaded=is_local,
                local_path=str(wav_path) if is_local and wav_path is not None else "",
                ref_text=ref_txt,
            )

    result = list(voices_by_id.values())
    if lang_filter:
        result = [v for v in result if v.language == lang_filter]
    return result


def get_available_models() -> List[str]:
    """Return suggested NeuTTS model identifiers."""
    return list(SUGGESTED_MODELS)


def get_available_codecs() -> List[str]:
    """Return suggested NeuCodec repository identifiers for Air/Nano backbones."""
    return list(SUGGESTED_CODECS)


def get_available_devices() -> List[str]:
    """Return supported device choices for NeuTTS backbones and codecs."""
    return list(SUGGESTED_DEVICES)


def get_available_speakers(model: str = DEFAULT_MODEL) -> List[str]:
    """Return suggested speaker IDs for ``model`` without eagerly loading weights."""
    family = classify_model_family(model)
    if family == "2e":
        return list(EXPRESSIVE_SPEAKERS)
    if family == "backbone":
        return ["", *(v.id for v in BACKBONE_SAMPLE_VOICES)]
    return list(MINI_DEFAULT_SPEAKERS)


def get_available_emotions() -> List[str]:
    """Return supported emotion labels for NeuTTS-2E."""
    return list(EXPRESSIVE_EMOTIONS)


__all__ = [
    "BACKBONE_SAMPLE_VOICES",
    "DEFAULT_CODEC_REPO",
    "DEFAULT_DEVICE",
    "DEFAULT_EMOTION",
    "DEFAULT_MODEL",
    "DEFAULT_SPEAKER",
    "EXPRESSIVE_EMOTIONS",
    "EXPRESSIVE_SPEAKERS",
    "EXPRESSIVE_VOICE_CATALOG",
    "LANGUAGE_NAMES",
    "MINI_DEFAULT_SPEAKERS",
    "MINI_SUPPORTED_LANGUAGES",
    "MINI_VOICE_CATALOG",
    "NEUTTS_INSTALL_HINT",
    "NEUTTS_REPO_URL",
    "NEUTTS_SAMPLES_BASE_URL",
    "SAMPLE_RATE",
    "SUGGESTED_CODECS",
    "SUGGESTED_DEVICES",
    "SUGGESTED_MODELS",
    "NeuTTSVoiceInfo",
    "classify_model_family",
    "default_speaker_for_language",
    "detect_neutts_language",
    "discover_installed_voices",
    "get_available_codecs",
    "get_available_devices",
    "get_available_emotions",
    "get_available_models",
    "get_available_speakers",
    "normalize_neutts_language",
    "required_capability_for_model",
    "resolve_neutts_language_and_speaker",
    "speaker_language",
]
