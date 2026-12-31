"""Shared language-aware TTS pronunciation normalization and pre-flight audit.

Keeps viewer-facing display captions (``captions.srt``) clean and readable while
transforming technical acronyms, symbols, math operators, units, file formats,
keyboard shortcuts, decimals, and scientific proper names into natural spoken
text for Annolid's TTS engines (Kokoro, Pocket TTS, NeuTTS, gTTS).

Pure standard-library module (zero eager Qt, NumPy, or ML imports) so lean
``annolid[gui]`` installations and CLI tools import it cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Mapping, Sequence

_DIGIT_WORDS: dict[str, str] = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}

# ---------------------------------------------------------------------------
# Language-neutral structural / punctuation patterns (safe for all languages)
# ---------------------------------------------------------------------------
_COMMON_CLEANUP_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Convert spaced or unspaced em/en dashes into a clean spoken pause instead
    # of letting downstream PDF hyphen cleaners glue words together.
    (re.compile(r"\s*[—–]\s*"), ", "),
    # Middle dots and bullets used in UI status readouts / pill strips.
    (re.compile(r"\s*[·•]\s*"), ", "),
    # Unicode ellipsis -> pause.
    (re.compile(r"\s*…\s*"), "... "),
)

# ---------------------------------------------------------------------------
# English technical acronyms, symbols, units, formats, and math operators.
# Ordered longest/most-specific first; word boundaries protect regular English
# words (e.g., lowercase "map", "mapping", "capable", "ram", "apiary").
# ---------------------------------------------------------------------------
_ENGLISH_SYMBOL_AND_SHORTCUT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Keyboard shortcuts (macOS / Windows / Linux)
    (
        re.compile(
            r"(?:⌘\s*/\s*Ctrl|Cmd\s*/\s*Ctrl|Command\s*/\s*Ctrl)\s*\+\s*(?:↵|Enter|Return)",
            re.IGNORECASE,
        ),
        "Command or Control Enter",
    ),
    (re.compile(r"⌘\s*\+\s*(?:↵|Enter|Return)", re.IGNORECASE), "Command Enter"),
    (re.compile(r"Ctrl\s*\+\s*(?:↵|Enter|Return)", re.IGNORECASE), "Control Enter"),
    (re.compile(r"\bCtrl\s*\+\s*Shift\s*\+\s*([A-Za-z0-9])\b"), r"Control Shift \1"),
    (re.compile(r"\bCtrl\s*\+\s*Alt\s*\+\s*([A-Za-z0-9])\b"), r"Control Alt \1"),
    (re.compile(r"\bCtrl\s*\+\s*([A-Za-z0-9])\b"), r"Control \1"),
    (re.compile(r"(?:\bCmd|⌘)\s*\+\s*([A-Za-z0-9])\b"), r"Command \1"),
    (re.compile(r"\[\s*/\s*\]\s*bracket\b", re.IGNORECASE), "left and right bracket"),
    (re.compile(r"\[\s*/\s*\]"), "left and right bracket"),
    # Screen resolutions & aspect ratios before general decimal / × rules
    (
        re.compile(r"\b(\d{3,4})\s*[×xX]\s*(\d{3,4})\b"),
        r"\1 by \2",
    ),
    (re.compile(r"\b16:9\b"), "16 by 9"),
    (re.compile(r"\b9:16\b"), "9 by 16"),
    (re.compile(r"\b4:3\b"), "4 by 3"),
    (re.compile(r"\b1:1\b"), "1 by 1"),
    # Multipliers (e.g., 3.16×, 2× when directly attached to a number)
    (re.compile(r"(?<=\d)\s*×"), " times"),
    (re.compile(r"\s*×\s*"), " times "),
    # Arrows & relations
    (re.compile(r"\s*(?:↔|<->)\s*"), " versus "),
    (re.compile(r"\s*(?:→|->|⇒)\s*"), " to "),
    (re.compile(r"\s*(?:←|<-)\s*"), " from "),
    (re.compile(r"\s*≈\s*"), " approximately "),
    (re.compile(r"\s*≠\s*"), " not equal to "),
    (re.compile(r"\s*≤\s*"), " less than or equal to "),
    (re.compile(r"\s*≥\s*"), " greater than or equal to "),
    (re.compile(r"\s*±\s*"), " plus or minus "),
    (re.compile(r"\s*∝\s*"), " proportional to "),
    (re.compile(r"\s*∞\s*"), " infinity "),
    (re.compile(r"√\s*"), "square root of "),
    (re.compile(r"∑\s*"), "sum of "),
    (re.compile(r"∫\s*"), "integral of "),
    (re.compile(r"∂\s*"), "partial "),
    (re.compile(r"∇\s*"), "gradient "),
    # Common superscripts & temperatures
    (re.compile(r"(?<=[A-Za-z0-9)\]])²"), " squared"),
    (re.compile(r"(?<=[A-Za-z0-9)\]])³"), " cubed"),
    (re.compile(r"(?<=[A-Za-z0-9)\]])⁻¹"), " inverse"),
    (re.compile(r"(?<=\d)\s*°\s*C\b"), " degrees Celsius"),
    (re.compile(r"(?<=\d)\s*°\s*F\b"), " degrees Fahrenheit"),
    (re.compile(r"(?<![\d.])1\s*°"), "1 degree"),
    (re.compile(r"(?<=\d)\s*°"), " degrees"),
    # Natural slash pairings in GUI/workflow copy (e.g., Before / After, MP4/AVI)
    (re.compile(r"\bBefore\s*/\s*After\b"), "Before and After"),
    (re.compile(r"\bUndo\s*/\s*Redo\b"), "Undo and Redo"),
    (re.compile(r"\bMP4\s*/\s*AVI\b"), "M P four or A V I"),
    (re.compile(r"\bGUI\s*/\s*CLI\b"), "G U I or C L I"),
    (re.compile(r"\bCPU\s*/\s*GPU\b"), "C P U or G P U"),
    # Standalone Unicode Greek letters (not part of another Greek word)
    (re.compile(r"(?<![\w])α(?![\w])"), "alpha"),
    (re.compile(r"(?<![\w])β(?![\w])"), "beta"),
    (re.compile(r"(?<![\w])γ(?![\w])"), "gamma"),
    (re.compile(r"(?<![\w])δ(?![\w])"), "delta"),
    (re.compile(r"(?<![\w])Δ(?![\w])"), "delta"),
    (re.compile(r"(?<![\w])ε(?![\w])"), "epsilon"),
    (re.compile(r"(?<![\w])ζ(?![\w])"), "zeta"),
    (re.compile(r"(?<![\w])η(?![\w])"), "eta"),
    (re.compile(r"(?<![\w])θ(?![\w])"), "theta"),
    (re.compile(r"(?<![\w])Θ(?![\w])"), "theta"),
    (re.compile(r"(?<![\w])κ(?![\w])"), "kappa"),
    (re.compile(r"(?<![\w])λ(?![\w])"), "lambda"),
    (re.compile(r"(?<![\w])Λ(?![\w])"), "lambda"),
    (re.compile(r"(?<![\w])μ(?![\w])"), "mu"),
    (re.compile(r"(?<![\w])ν(?![\w])"), "nu"),
    (re.compile(r"(?<![\w])ξ(?![\w])"), "xi"),
    (re.compile(r"(?<![\w])π(?![\w])"), "pi"),
    (re.compile(r"(?<![\w])Π(?![\w])"), "pi"),
    (re.compile(r"(?<![\w])ρ(?![\w])"), "rho"),
    (re.compile(r"(?<![\w])σ(?![\w])"), "sigma"),
    (re.compile(r"(?<![\w])Σ(?![\w])"), "sigma"),
    (re.compile(r"(?<![\w])τ(?![\w])"), "tau"),
    (re.compile(r"(?<![\w])φ(?![\w])"), "phi"),
    (re.compile(r"(?<![\w])Φ(?![\w])"), "phi"),
    (re.compile(r"(?<![\w])χ(?![\w])"), "chi"),
    (re.compile(r"(?<![\w])ψ(?![\w])"), "psi"),
    (re.compile(r"(?<![\w])Ψ(?![\w])"), "psi"),
    (re.compile(r"(?<![\w])ω(?![\w])"), "omega"),
    (re.compile(r"(?<![\w])Ω(?![\w])"), "omega"),
)

_ENGLISH_ACRONYM_AND_UNIT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Detection & ML benchmarks
    (
        re.compile(r"\bmAP@0\.5:0\.95\b"),
        "M A-P at zero point five to zero point nine five",
    ),
    (re.compile(r"\bmAP@0\.50\b"), "M A-P at zero point five zero"),
    (re.compile(r"\bmAP@0\.5\b"), "M A-P at zero point five"),
    (re.compile(r"\bmAP\b"), "M A-P"),
    (re.compile(r"\bIoU\b"), "I O U"),
    (re.compile(r"\bPASCAL VOC\b"), "PASCAL V O C"),
    (re.compile(r"\bR-CNN\b"), "R C N N"),
    (re.compile(r"\bPR\s+curve\b"), "P R curve"),
    (re.compile(r"\bAUROC\b"), "A U R O C"),
    (re.compile(r"\bROC\b"), "R O C"),
    (re.compile(r"\bAUC\b"), "A U C"),
    (re.compile(r"\bOKS\b"), "O K S"),
    (re.compile(r"\bNMS\b"), "N M S"),
    (re.compile(r"\bAP\b"), "A-P"),
    (re.compile(r"\bTP\b"), "T P"),
    (re.compile(r"\bFP\b"), "F P"),
    (re.compile(r"\bFN\b"), "F N"),
    (re.compile(r"\bTN\b"), "T N"),
    (re.compile(r"\bRMSE\b"), "R M S E"),
    (re.compile(r"\bMAE\b"), "M A E"),
    (re.compile(r"\bMSE\b"), "M S E"),
    # File extensions in prose (e.g., fish.mp4, storyboard.json, captions.srt)
    (re.compile(r"(?<=\w)\.mp4\b", re.IGNORECASE), " dot M P four"),
    (re.compile(r"(?<=\w)\.avi\b", re.IGNORECASE), " dot A V I"),
    (re.compile(r"(?<=\w)\.png\b", re.IGNORECASE), " dot P N G"),
    (re.compile(r"(?<=\w)\.jpe?g\b", re.IGNORECASE), " dot J peg"),
    (re.compile(r"(?<=\w)\.json\b", re.IGNORECASE), " dot jay-son"),
    (re.compile(r"(?<=\w)\.ya?ml\b", re.IGNORECASE), " dot yammel"),
    (re.compile(r"(?<=\w)\.srt\b", re.IGNORECASE), " dot S R T"),
    (re.compile(r"(?<=\w)\.wav\b", re.IGNORECASE), " dot wave"),
    (re.compile(r"(?<=\w)\.csv\b", re.IGNORECASE), " dot C S V"),
    (re.compile(r"(?<=\w)\.pdf\b", re.IGNORECASE), " dot P D F"),
    (re.compile(r"(?<=\w)\.onnx\b", re.IGNORECASE), " dot onyx"),
    (re.compile(r"(?<=\w)\.py\b", re.IGNORECASE), " dot pie"),
    (re.compile(r"(?<=\w)\.txt\b", re.IGNORECASE), " dot text"),
    # Media, video, audio & software ecosystems
    (re.compile(r"\bEBU\s+R128\b"), "E B U R one twenty eight"),
    (re.compile(r"\bH\.264\b"), "H two sixty four"),
    (re.compile(r"\bH\.265\b"), "H two sixty five"),
    (re.compile(r"\bFFmpeg\b", re.IGNORECASE), "F F mpeg"),
    (re.compile(r"\bONNX\b"), "onyx"),
    (re.compile(r"\bCoreML\b"), "Core M L"),
    (re.compile(r"\bCUDA\b"), "koo-dah"),
    (re.compile(r"\bPyTorch\b"), "Pie Torch"),
    (re.compile(r"\bPySide6\b"), "Pie Side six"),
    (re.compile(r"\bNumPy\b"), "num-pie"),
    (re.compile(r"\bSciPy\b"), "sigh-pie"),
    (re.compile(r"\bOpenCV\b"), "Open C V"),
    (re.compile(r"\bMuJoCo\b"), "moo-joh-koh"),
    (re.compile(r"\bLaTeX\b"), "lah-tek"),
    (re.compile(r"\bThree\.js\b"), "Three J S"),
    (re.compile(r"\bWebGL\b"), "Web G L"),
    (re.compile(r"\bGitHub\b"), "Git Hub"),
    (re.compile(r"\bPyPI\b"), "Pie P I"),
    (re.compile(r"\bLabelMe\b"), "Label Me"),
    (re.compile(r"\bSQL\b"), "sequel"),
    (re.compile(r"\bSHA-?256\b"), "shah two fifty six"),
    (re.compile(r"\bMD5\b"), "M D five"),
    (re.compile(r"\bMP4s\b"), "M P fours"),
    (re.compile(r"\bMP4\b"), "M P four"),
    (re.compile(r"\bAVI\b"), "A V I"),
    (re.compile(r"\bPNGs\b"), "P N Gs"),
    (re.compile(r"\bPNG\b"), "P N G"),
    (re.compile(r"\bJPEGs\b"), "J pegs"),
    (re.compile(r"\bJPEG\b"), "J peg"),
    (re.compile(r"\bJPG\b"), "J peg"),
    (re.compile(r"\bWAVs\b"), "wave files"),
    (re.compile(r"\bWAV\b"), "wave"),
    (re.compile(r"\bSRT\b"), "S R T"),
    (re.compile(r"\bCSV\b"), "C S V"),
    (re.compile(r"\bSVG\b"), "S V G"),
    (re.compile(r"\bHTML5\b"), "H T M L five"),
    (re.compile(r"\bPDFs\b"), "P D Fs"),
    (re.compile(r"\bPDF\b"), "P D F"),
    (re.compile(r"\bAAC\b"), "A A C"),
    (re.compile(r"\bLUFS\b"), "luffs"),
    (re.compile(r"\bdBTP\b"), "decibels true peak"),
    (re.compile(r"\b1080p\b"), "ten eighty P"),
    (re.compile(r"\b720p\b"), "seven twenty P"),
    (re.compile(r"\b4K\b"), "four K"),
    # General computing / AI / architecture acronyms
    (re.compile(r"\bFPS\b"), "F P S"),
    (re.compile(r"\bGPU\b"), "G P U"),
    (re.compile(r"\bGPUs\b"), "G P Us"),
    (re.compile(r"\bCPU\b"), "C P U"),
    (re.compile(r"\bCPUs\b"), "C P Us"),
    (re.compile(r"\bMPS\b"), "M P S"),
    (re.compile(r"\bVRAM\b"), "V ram"),
    (re.compile(r"\bGUI\b"), "G U I"),
    (re.compile(r"\bUI\b"), "U I"),
    (re.compile(r"\bUX\b"), "U X"),
    (re.compile(r"\bAI\b"), "A I"),
    (re.compile(r"\bML\b"), "M L"),
    (re.compile(r"\bTTS\b"), "T T S"),
    (re.compile(r"\bASR\b"), "A S R"),
    (re.compile(r"\bOCR\b"), "O C R"),
    (re.compile(r"\bVOS\b"), "V O S"),
    (re.compile(r"\bDiT\b"), "D I T"),
    (re.compile(r"\bVAE\b"), "V A E"),
    (re.compile(r"\bCFG\b"), "C F G"),
    (re.compile(r"\bCNN\b"), "C N N"),
    (re.compile(r"\bRNN\b"), "R N N"),
    (re.compile(r"\bMLP\b"), "M L P"),
    (re.compile(r"\bLLM\b"), "L L M"),
    (re.compile(r"\bLLMs\b"), "L L Ms"),
    (re.compile(r"\bVLM\b"), "V L M"),
    (re.compile(r"\bVLMs\b"), "V L Ms"),
    (re.compile(r"\bSGD\b"), "S G D"),
    (re.compile(r"\bRGBA\b"), "R G B A"),
    (re.compile(r"\bRGB\b"), "R G B"),
    (re.compile(r"\bPDE\b"), "P D E"),
    (re.compile(r"\bODE\b"), "O D E"),
    (re.compile(r"\bPCA\b"), "P C A"),
    (re.compile(r"\bSVD\b"), "S V D"),
    (re.compile(r"\bFFT\b"), "F F T"),
    (re.compile(r"\bDFT\b"), "D F T"),
    (re.compile(r"\bKL\b"), "K L"),
    (re.compile(r"\bGQA\b"), "G Q A"),
    (re.compile(r"\bMHA\b"), "M H A"),
    (re.compile(r"\bKV\b"), "K V"),
    (re.compile(r"\bRoPE\b"), "rope"),
    (re.compile(r"\bReLU\b"), "ray-loo"),
    (re.compile(r"\bGELU\b"), "jay-loo"),
    (re.compile(r"\bLoRA\b"), "low-rah"),
    (re.compile(r"\bRLHF\b"), "R L H F"),
    (re.compile(r"\bDPO\b"), "D P O"),
    (re.compile(r"\bPPO\b"), "P P O"),
    (re.compile(r"\bSFT\b"), "S F T"),
    (re.compile(r"\bMCMC\b"), "M C M C"),
    (re.compile(r"\bHMAC\b"), "H-mac"),
    (re.compile(r"\bECDSA\b"), "E C D S A"),
    (re.compile(r"\bAES\b"), "A E S"),
    (re.compile(r"\bRSA\b"), "R S A"),
    (re.compile(r"\bSHA\b"), "shah"),
    (re.compile(r"\bPKI\b"), "P K I"),
    (re.compile(r"\bCBC\b"), "C B C"),
    (re.compile(r"\bGCM\b"), "G C M"),
    (re.compile(r"\bECB\b"), "E C B"),
    (re.compile(r"\bFP32\b"), "F P thirty two"),
    (re.compile(r"\bFP16\b"), "F P sixteen"),
    (re.compile(r"\bBF16\b"), "B F sixteen"),
    (re.compile(r"\bINT8\b"), "int eight"),
    (re.compile(r"\bINT4\b"), "int four"),
    (re.compile(r"\bNaN\b"), "not a number"),
    (re.compile(r"\bNaNs\b"), "not a numbers"),
    (re.compile(r"\bSRAM\b"), "S ram"),
    (re.compile(r"\bHBM\b"), "H B M"),
    (re.compile(r"\bLogSumExp\b"), "log sum exp"),
    (re.compile(r"\bargmax\b"), "arg max"),
    (re.compile(r"\bargmin\b"), "arg min"),
    (re.compile(r"\bAPI\b"), "A P I"),
    (re.compile(r"\bAPIs\b"), "A P Is"),
    (re.compile(r"\bCLI\b"), "C L I"),
    (re.compile(r"\bSDK\b"), "S D K"),
    (re.compile(r"\bMCP\b"), "M C P"),
    (re.compile(r"\bURLs\b"), "U R Ls"),
    (re.compile(r"\bURL\b"), "U R L"),
    (re.compile(r"\bKPI\b"), "K P I"),
    (re.compile(r"\bQC\b"), "Q C"),
    (re.compile(r"\bIRR\b"), "I R R"),
    (re.compile(r"\bJSON\b"), "jay-son"),
    (re.compile(r"\bYAML\b"), "yammel"),
    (re.compile(r"\bTCP\b"), "T C P"),
    (re.compile(r"\bUDP\b"), "U D P"),
    (re.compile(r"\bHTTP\b"), "H T T P"),
    (re.compile(r"\bHTTPS\b"), "H T T P S"),
    (re.compile(r"\bWi-Fi\b"), "Why Fie"),
    (re.compile(r"\bMRI\b"), "M R I"),
    (re.compile(r"\bEM\b"), "E M"),
    (re.compile(r"\bRF\b"), "R F"),
    (re.compile(r"\bAC\b"), "A C"),
    (re.compile(r"\bDC\b"), "D C"),
    (re.compile(r"\bGHz\b"), "gigahertz"),
    (re.compile(r"\bMHz\b"), "megahertz"),
    (re.compile(r"\bkHz\b"), "kilohertz"),
    (re.compile(r"\bHz\b"), "hertz"),
    (re.compile(r"\bm/s\b"), "meters per second"),
    (re.compile(r"\b3D\b"), "three D"),
    (re.compile(r"\b2D\b"), "two D"),
    (re.compile(r"\b1D\b"), "one D"),
    # Medical / physical imaging & spectroscopy units
    (re.compile(r"\bCT\b"), "C T"),
    (re.compile(r"\bFBP\b"), "F B P"),
    (re.compile(r"\bSART\b"), "S A R T"),
    (re.compile(r"\bSIRT\b"), "S I R T"),
    (re.compile(r"\bMBIR\b"), "M B I R"),
    (re.compile(r"\bFDK\b"), "F D K"),
    (re.compile(r"\bPCCT\b"), "P C C T"),
    (re.compile(r"\bPSF\b"), "P S F"),
    (re.compile(r"\bSNR\b"), "S N R"),
    (re.compile(r"\bCNR\b"), "C N R"),
    (re.compile(r"\bHU\b"), "Hounsfield units"),
    (re.compile(r"\bkVp\b"), "kilovolts peak"),
    (re.compile(r"\bmAs\b"), "milliampere seconds"),
    (re.compile(r"\bmSv\b"), "millisieverts"),
    (re.compile(r"\bCSIRO\b"), "C S I R O"),
    (re.compile(r"\bPNAS\b"), "P N A S"),
    (re.compile(r"\bX-rays\b"), "X rays"),
    (re.compile(r"\bX-ray\b"), "X ray"),
    (re.compile(r"\bEMI\b"), "E M I"),
    (re.compile(r"\bRAF\b"), "R A F"),
    (re.compile(r"\bDHSS\b"), "D H S S"),
    (re.compile(r"\bUV-Vis\b"), "U V Vis"),
    (re.compile(r"\bNIR\b"), "near infrared"),
    (re.compile(r"\bUV\b"), "U V"),
    (re.compile(r"\bIR\b"), "infrared"),
    (re.compile(r"\bLEDs\b"), "L E Dees"),
    (re.compile(r"\bLED\b"), "L E D"),
    (re.compile(r"\bSpO2\b"), "S P O two"),
    (re.compile(r"\bHbO2\b"), "H B O two"),
    (re.compile(r"\bCO2\b"), "C O two"),
    (re.compile(r"\bDNA\b"), "D N A"),
    (re.compile(r"\bRNA\b"), "R N A"),
    (re.compile(r"\bpH\b"), "P H"),
    (re.compile(r"\bOD600\b"), "O D six hundred"),
    (re.compile(r"\bmol/L\b"), "moles per liter"),
    # Numeric units (guarded by preceding digit so ordinary words are untouched)
    (re.compile(r"(?<![\d.])1\s*px\b"), "1 pixel"),
    (re.compile(r"(?<=\d)\s*px\b"), " pixels"),
    (re.compile(r"(?<![\d.])1\s*ms\b"), "1 millisecond"),
    (re.compile(r"(?<=\d)\s*ms\b"), " milliseconds"),
    (re.compile(r"(?<=\d)\s*fps\b", re.IGNORECASE), " frames per second"),
    (re.compile(r"(?<=\d)\s*GiB\b"), " gigabytes"),
    (re.compile(r"(?<=\d)\s*MiB\b"), " megabytes"),
    (re.compile(r"(?<=\d)\s*TB\b"), " terabytes"),
    (re.compile(r"(?<=\d)\s*GB\b"), " gigabytes"),
    (re.compile(r"(?<=\d)\s*MB\b"), " megabytes"),
    (re.compile(r"(?<=\d)\s*KB\b"), " kilobytes"),
    (re.compile(r"(?<=\d)\s*dB\b"), " decibels"),
    (re.compile(r"(?<![\d.])1\s*nm\b"), "1 nanometer"),
    (re.compile(r"(?<![\d.])1\s*cm\b"), "1 centimeter"),
    (re.compile(r"(?<![\d.])1\s*mm\b"), "1 millimeter"),
    (re.compile(r"(?<=\d)\s*nm\b"), " nanometers"),
    (re.compile(r"(?<=\d)\s*cm\b"), " centimeters"),
    (re.compile(r"(?<=\d)\s*mm\b"), " millimeters"),
    (re.compile(r"(?<=\d)\s*mM\b"), " millimolar"),
    (re.compile(r"(?<=\d)\s*μM\b"), " micromolar"),
    (re.compile(r"(?<=\d)\s*μm\b"), " micrometers"),
    (re.compile(r"(?<=\d)\s*μs\b"), " microseconds"),
    (re.compile(r"(?<=\d)\s*μL\b"), " microliters"),
    (re.compile(r"(?<=\d)\s*mL\b"), " milliliters"),
    (re.compile(r"(?<=\d)\s*%"), " percent"),
    (re.compile(r"\blog10\b"), "log base ten"),
    (re.compile(r"\bGT\b"), "ground truth"),
)

# Frequently mispronounced scientific & mathematical surnames in English TTS.
# Applied ONLY when target language is English so native-language TTS engines
# keep their natural native pronunciation.
_ENGLISH_SCIENTIST_NAME_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bKullback-Leibler\b"), "Kool-bahk Libe-ler"),
    (re.compile(r"\bNavier-Stokes\b"), "Nah-vyay Stokes"),
    (re.compile(r"\bvon Neumann\b"), "von Noy-mun"),
    (re.compile(r"\bde Broglie\b"), "duh Broy"),
    (re.compile(r"\bL['’]H[oô]pital\b"), "Loh-pee-tahl"),
    (re.compile(r"\bEuler\b"), "Oiler"),
    (re.compile(r"\bCauchy\b"), "Koh-shee"),
    (re.compile(r"\bPoincar[eé]\b"), "Pwan-kah-ray"),
    (re.compile(r"\bFourier\b"), "Foo-ree-ay"),
    (re.compile(r"\bLagrange\b"), "Lah-grahnj"),
    (re.compile(r"\bLaplace\b"), "Lah-plahss"),
    (re.compile(r"\bLegendre\b"), "Luh-zhahn-druh"),
    (re.compile(r"\bB[eé]zier\b"), "Bez-ee-ay"),
    (re.compile(r"\bSchr[oö]dinger\b"), "Shroh-ding-er"),
    (re.compile(r"\bG[oö]del\b"), "Guh-del"),
    (re.compile(r"\bM[oö]bius\b"), "Moh-bee-us"),
    (re.compile(r"\bNoether\b"), "Nur-ter"),
    (re.compile(r"\bRiemann\b"), "Ree-mahn"),
    (re.compile(r"\bLebesgue\b"), "Luh-beg"),
    (re.compile(r"\bDirichlet\b"), "Deer-ee-klay"),
    (re.compile(r"\bChebyshev\b"), "Cheb-ih-shev"),
    (re.compile(r"\bCholesky\b"), "Koh-less-kee"),
    (re.compile(r"\bBayesian\b"), "Bay-zhun"),
    (re.compile(r"\bBayes\b"), "Bayz"),
    (re.compile(r"\bPoisson\b"), "Pwah-sawn"),
    (re.compile(r"\bBernoulli\b"), "Ber-noo-lee"),
    (re.compile(r"\bFeynman\b"), "Fine-mun"),
    (re.compile(r"\bHuygens\b"), "Hoy-genz"),
    (re.compile(r"\bAmp[eè]re\b"), "Ahm-pair"),
    (re.compile(r"\b[AÅ]ngstr[oö]m\b"), "Ang-strum"),
    (re.compile(r"\bHeisenberg\b"), "High-zen-berg"),
    (re.compile(r"\bGalois\b"), "Gal-wah"),
    (re.compile(r"\bDescartes\b"), "Day-kart"),
    (re.compile(r"\bB[eé]zout\b"), "Bay-zoo"),
    (re.compile(r"\bCayley\b"), "Kay-lee"),
    (re.compile(r"\bWigner\b"), "Vig-ner"),
    (re.compile(r"\bRamanujan\b"), "Rah-mah-noo-jun"),
    (re.compile(r"\bLorentz\b"), "Lor-ents"),
    (re.compile(r"\bMinkowski\b"), "Min-kov-skee"),
    (re.compile(r"\bHadamard\b"), "Hah-dah-mar"),
    (re.compile(r"\bLeibniz\b"), "Libe-nits"),
    (re.compile(r"\bWasserstein\b"), "Vah-ser-stine"),
    (re.compile(r"\bMahalanobis\b"), "Mah-hah-lah-noh-bis"),
)

_DECIMAL_RE = re.compile(r"(?<![A-Za-z0-9.])(-?)(\d+)\.(\d+)(?![A-Za-z0-9]|\.\d)")
_SEMVER_RE = re.compile(r"\bv(\d+)\.(\d+)\.(\d+)\b")
_SHORT_VER_RE = re.compile(r"\bv(\d+)\.(\d+)\b(?!\.\d)")

# Common English words that may legitimately appear in ALL CAPS in headings/emphasis
# and should NOT trigger an unresolved-acronym audit warning.
_SAFE_UPPER_WORDS: frozenset[str] = frozenset(
    {
        "ALL",
        "AND",
        "ANY",
        "ARE",
        "BUT",
        "CAN",
        "END",
        "FOR",
        "GET",
        "HOW",
        "NEW",
        "NOT",
        "NOW",
        "OFF",
        "ONE",
        "OUR",
        "OUT",
        "RUN",
        "SEE",
        "SET",
        "THE",
        "TOP",
        "TRY",
        "TWO",
        "USE",
        "WHY",
        "YES",
        "YOU",
        "ZERO",
        "STEP",
        "MODE",
        "EDIT",
        "LIVE",
        "FAST",
        "REAL",
        "FULL",
        "FREE",
        "AUTO",
        "SAFE",
        "OPEN",
        "SAVE",
        "NEXT",
        "STOP",
        "PLAY",
        "LOCK",
        "MASK",
        "SYNC",
        "TEST",
        "DEMO",
        "CLIP",
        "BOTH",
        "EACH",
        "HERE",
        "JUST",
        "KEEP",
        "ONLY",
        "WITH",
        "FROM",
        "INTO",
        "OVER",
        "THIS",
        "THAT",
        "YOUR",
        "WHAT",
        "WHEN",
        "PURE",
        "TRUE",
        "PASCAL",
        "CREATE",
        "INPAINT",
        "COMPOSE",
        "ANNOLID",
        "ARRIVE",
        "CUTIE",
        "BORIS",
        "SLEAP",
        "YOLO",
        "YOLOE",
        "COCO",
        "SAM",
        "TIFF",
    }
)

_RAW_LATEX_RE = re.compile(
    r"\\(?:frac|sum|int|sqrt|alpha|beta|gamma|theta|lambda|sigma|begin|left|right)\b|\$[^$]+\$"
)
_RAW_SNAKE_CODE_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+){1,}\b")
_RAW_CLI_FLAG_RE = re.compile(r"(?<!\w)--[a-z][a-z0-9-]+\b")
_RAW_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_UNRESOLVED_ACRONYM_RE = re.compile(r"\b[A-Z]{3,6}\b")
_RAW_SYMBOL_RE = re.compile(r"[×→←↔≈≠≤≥±∞√∑∫∂∇αβγδεθλμπρστφψωΔΣΦΨΩ⌘↵]")


def is_english_language(lang: str | None) -> bool:
    """Return True when ``lang`` resolves to English (or unspecified default)."""
    raw = str(lang or "").strip().lower().replace("_", "-")
    if not raw or raw == "auto":
        return True
    return raw == "en" or raw.startswith("en-")


def _speak_decimal(match: re.Match[str]) -> str:
    sign, whole, frac = match.group(1), match.group(2), match.group(3)
    prefix = "minus " if sign == "-" else ""
    whole_spoken = _DIGIT_WORDS.get(whole, whole)
    frac_spoken = " ".join(_DIGIT_WORDS.get(ch, ch) for ch in frac)
    return f"{prefix}{whole_spoken} point {frac_spoken}"


def _speak_semver(match: re.Match[str]) -> str:
    a, b, c = match.group(1), match.group(2), match.group(3)
    return f"version {a} point {b} point {c}"


def _apply_extra_pronunciations(
    text: str, extra_pronunciations: Mapping[str, str]
) -> tuple[str, list[tuple[str, str]]]:
    """Apply caller-provided pronunciation overrides longest-key-first with masking.

    Substituted spans are replaced with private-use sentinels until built-in
    normalization finishes so user overrides (for example ``{"ONNX": "ONNX Runtime"}``)
    are never re-rewritten by built-in patterns, and literal backslashes in
    replacement values are preserved safely.
    """
    out = text
    placeholders: list[tuple[str, str]] = []
    # Sort longest keys first so specific tokens (e.g. "mAP@0.5") beat shorter
    # substrings (e.g. "mAP").
    items = sorted(
        ((str(k), str(v)) for k, v in extra_pronunciations.items() if str(k)),
        key=lambda kv: len(kv[0]),
        reverse=True,
    )
    for src, dst in items:
        starts_word = bool(re.match(r"\w", src[0]))
        ends_word = bool(re.match(r"\w", src[-1]))
        prefix = r"(?<!\w)" if starts_word else ""
        suffix = r"(?!\w)" if ends_word else ""
        pat = re.compile(f"{prefix}{re.escape(src)}{suffix}")
        if not pat.search(out):
            continue
        token = f"\ue000EXTRA{len(placeholders)}\ue001"
        placeholders.append((token, dst))
        out = pat.sub(lambda _m, _tok=token: _tok, out)
    return out, placeholders


def normalize_tts_text(
    text: str,
    *,
    lang: str | None = "en-us",
    extra_pronunciations: Mapping[str, str] | None = None,
    spell_decimals: bool = True,
    normalize_names: bool = True,
    normalize_symbols: bool = True,
) -> str:
    """Convert clean technical caption text into phonemizer-friendly spoken text.

    Language-aware:
    - Always applies caller ``extra_pronunciations`` and safe dash/bullet cleanup.
    - Applies English symbol, acronym, unit, decimal, and scientific-surname rules
      only when ``lang`` is English so non-English scripts (``zh``, ``ja``, ``ko``,
      ``fr``, ``de``, ``es``, ``pt``, ``it``) are never polluted with English words.
    """
    out = str(text or "").strip()
    if not out:
        return ""

    placeholders: list[tuple[str, str]] = []
    if extra_pronunciations:
        out, placeholders = _apply_extra_pronunciations(out, extra_pronunciations)

    english = is_english_language(lang)

    if english and normalize_symbols:
        for pat, repl in _ENGLISH_SYMBOL_AND_SHORTCUT_PATTERNS:
            out = pat.sub(repl, out)

    for pat, repl in _COMMON_CLEANUP_PATTERNS:
        out = pat.sub(repl, out)

    if english:
        for pat, repl in _ENGLISH_ACRONYM_AND_UNIT_PATTERNS:
            out = pat.sub(repl, out)
        if normalize_names:
            for pat, repl in _ENGLISH_SCIENTIST_NAME_PATTERNS:
                out = pat.sub(repl, out)
        out = _SEMVER_RE.sub(_speak_semver, out)
        out = _SHORT_VER_RE.sub(r"version \1 point \2", out)
        if spell_decimals:
            out = _DECIMAL_RE.sub(_speak_decimal, out)

    for token, dst in placeholders:
        out = out.replace(token, dst)

    out = re.sub(r"\s+([,.;:!?])", r"\1", out)
    out = re.sub(r",\s*,+", ",", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out


def detect_document_language(
    texts: Sequence[str],
    *,
    fallback_lang: str = "en",
) -> tuple[str, float]:
    """Detect one consistent language across an entire multi-scene/multi-beat script.

    Running language detection on the full combined script prevents single short
    utterances containing European surnames (e.g. "Schrödinger", "Poincaré") or
    technical symbols from flipping a multilingual TTS engine into the wrong
    accent mid-video.
    """
    from annolid.agents.neutts_catalog import detect_neutts_language

    joined = " ".join(str(t or "").strip() for t in texts if str(t or "").strip())
    if not joined:
        return detect_neutts_language("", fallback_lang=fallback_lang)
    return detect_neutts_language(joined, fallback_lang=fallback_lang)


@dataclass(frozen=True)
class PronunciationAuditItem:
    """Audit result for one scene or beat narration entry."""

    id: str
    caption: str
    spoken: str
    words: int
    detected_lang: str
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "caption": self.caption,
            "spoken": self.spoken,
            "words": self.words,
            "detected_lang": self.detected_lang,
            "warnings": list(self.warnings),
        }


def audit_narration_pronunciation(
    items: Sequence[Mapping[str, Any]],
    *,
    lang: str | None = None,
    extra_pronunciations: Mapping[str, str] | None = None,
    normalize: bool = True,
) -> dict[str, Any]:
    """Audit caption vs spoken TTS text, language consistency, and pronunciation hazards.

    Each entry in ``items`` may provide ``id``, ``caption`` (or ``narration`` /
    ``text``), and optional explicit ``tts`` override.
    """
    from annolid.agents.neutts_catalog import (
        detect_neutts_language,
        normalize_neutts_language,
    )

    captions = [
        str(it.get("caption") or it.get("narration") or it.get("text") or "").strip()
        for it in items
    ]
    explicit_lang = normalize_neutts_language(lang or "")
    doc_lang, doc_conf = (
        (explicit_lang, 1.0)
        if explicit_lang is not None
        else detect_document_language(captions, fallback_lang="en")
    )
    effective_lang = (
        lang if (lang and str(lang).strip().lower() != "auto") else doc_lang
    )

    audited: list[PronunciationAuditItem] = []
    all_warnings: list[str] = []

    for idx, (it, cap) in enumerate(zip(items, captions), start=1):
        item_id = str(it.get("id") or f"item_{idx:02d}")
        explicit_tts = it.get("tts")
        if explicit_tts is not None and str(explicit_tts).strip():
            spoken = str(explicit_tts).strip()
        elif normalize:
            spoken = normalize_tts_text(
                cap,
                lang=effective_lang,
                extra_pronunciations=extra_pronunciations,
            )
        else:
            spoken = cap

        item_lang, item_conf = detect_neutts_language(
            cap or spoken, fallback_lang=doc_lang
        )
        warns: list[str] = []

        if item_lang != doc_lang and item_conf >= 0.70:
            warns.append(
                f"Detected language '{item_lang}' (conf={item_conf:.2f}) differs from document language '{doc_lang}'."
            )
        if _RAW_LATEX_RE.search(spoken):
            warns.append(
                "Contains raw LaTeX markup ($...$ or \\command) in spoken TTS text; add a clean `tts` override."
            )
        if _RAW_URL_RE.search(spoken):
            warns.append(
                "Contains raw URL in spoken TTS text; replace with a natural spoken reference."
            )
        if _RAW_CLI_FLAG_RE.search(spoken):
            warns.append(
                "Contains raw CLI --flag syntax in spoken TTS text; consider spelling out naturally."
            )
        snake_hits = _RAW_SNAKE_CODE_RE.findall(spoken)
        if snake_hits:
            sample = ", ".join(sorted(set(snake_hits))[:3])
            warns.append(
                f"Contains snake_case identifier(s) ({sample}); TTS may read underscores awkwardly."
            )
        raw_syms = sorted(set(_RAW_SYMBOL_RE.findall(spoken)))
        if raw_syms:
            warns.append(
                f"Contains raw symbol(s) ({''.join(raw_syms)}) in spoken TTS text."
            )
        if is_english_language(effective_lang):
            acronyms = sorted(
                {
                    tok
                    for tok in _UNRESOLVED_ACRONYM_RE.findall(spoken)
                    if tok not in _SAFE_UPPER_WORDS
                }
            )
            if acronyms:
                warns.append(
                    f"Unnormalized uppercase acronym(s): {', '.join(acronyms[:5])}; verify pronunciation or add to extra_pronunciations."
                )

        for w in warns:
            all_warnings.append(f"[{item_id}] {w}")

        audited.append(
            PronunciationAuditItem(
                id=item_id,
                caption=cap,
                spoken=spoken,
                words=len(re.findall(r"\S+", cap)),
                detected_lang=item_lang,
                warnings=tuple(warns),
            )
        )

    return {
        "document_lang": doc_lang,
        "document_lang_confidence": round(float(doc_conf), 3),
        "effective_lang": effective_lang,
        "items_count": len(audited),
        "warning_count": len(all_warnings),
        "warnings": all_warnings,
        "items": [a.to_dict() for a in audited],
    }


__all__ = [
    "PronunciationAuditItem",
    "audit_narration_pronunciation",
    "detect_document_language",
    "is_english_language",
    "normalize_tts_text",
]
