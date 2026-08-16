#!/Users/mu/Projects/faster-whisper/.venv/bin/python
import argparse
import subprocess
import os
import sys
import math
import time
import asyncio
import warnings
import re
import numpy as np
from queue import Queue
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from faster_whisper import WhisperModel
from googletrans import Translator
from deepmultilingualpunctuation import PunctuationModel

# --- Global Model Cache ---
MODEL_CACHE = {"name": None, "instance": None}
DETECTOR_CACHE = {"instance": None}
PUNCT_CACHE = {"instance": None}


def get_silicon_specs(args):
    """
    Determine an appropriate CPU thread count for Whisper on Apple Silicon.

    Strategy:
      - Detect CPU brand string and number of physical cores.
      - Classify M-series chips into performance tiers.
      - Use a conservative default (total_cores - 2) for interactive use.
      - Allow --cores N or --max to override.

    This function is designed to work across M1, M2, M3, and M4 families,
    including Pro/Max/Ultra variants.
    """

    try:
        brand = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"]
        ).strip().decode()
    except Exception:
        brand = "Generic Apple Silicon"

    try:
        physical_cores = int(
            subprocess.check_output(
                ["sysctl", "-n", "hw.physicalcpu"]
            ).strip().decode()
        )
    except Exception:
        # Fallback if hw.physicalcpu is unavailable.
        physical_cores = 8

    # Classify the chip family based on the brand string.
    # This is intentionally broad; exact SKU detection is not required.
    is_m4 = "M4" in brand
    is_m3 = "M3" in brand
    is_m2 = "M2" in brand
    is_m1 = "M1" in brand

    # Default policy: use all physical cores minus 2 for interactive use.
    # This leaves headroom for the OS and other apps.
    default_threads = max(2, physical_cores - 2)

    if args.cores:
        if args.cores.lower() == "max":
            # --cores max: use all physical cores.
            threads = physical_cores
        else:
            # Explicit numeric override.
            threads = max(1, int(args.cores))

    elif args.max:
        # --max: same as --cores max.
        threads = physical_cores

    else:
        # Default interactive mode.
        threads = default_threads

    # Build a friendly description string.
    chip_family = (
        "M4" if is_m4 else
        "M3" if is_m3 else
        "M2" if is_m2 else
        "M1" if is_m1 else
        "Apple Silicon"
    )

    friendly_name = f"{chip_family} ({physical_cores} physical cores)"

    return {
        "name": friendly_name,
        "threads": threads,
        "compute_type": "int8"
    }
    
warnings.filterwarnings("ignore", category=RuntimeWarning)

# Subtitle timing policy.
MAX_CHARS_PER_LINE = 42
MIN_SUBTITLE_DURATION = 0.85
MAX_SUBTITLE_DURATION = 6.00
SHORT_CUE_MAX_DURATION = 2.50

LANG_MAP = {
    'en': 'English', 'zh': 'Chinese', 'hi': 'Hindi', 'es': 'Spanish', 'fr': 'French',
    'ar': 'Arabic', 'bn': 'Bengali', 'pt': 'Portuguese', 'ru': 'Russian', 'ur': 'Urdu',
    'id': 'Indonesian', 'de': 'German', 'ja': 'Japanese', 'pa': 'Punjabi', 'mr': 'Marathi',
    'te': 'Telugu', 'tr': 'Turkish', 'ta': 'Tamil', 'vi': 'Vietnamese', 'ko': 'Korean'
}

def get_colours(use_colour=True):
    names = [
        "GREEN", "YELLOW", "RED", "CYAN", "MAGENTA",
        "WHITE", "GREY", "BLUE", "ORANGE", "RESET"
    ]

    if not use_colour:
        return {name: "" for name in names}

    return {
        "GREEN": "\033[92m",
        "YELLOW": "\033[93m",
        "RED": "\033[91m",
        "CYAN": "\033[96m",
        "MAGENTA": "\033[95m",
        "WHITE": "\033[97m",
        "GREY": "\033[38;5;248m",
        "BLUE": "\033[94m",
        "ORANGE": "\033[38;5;208m",
        "RESET": "\033[0m"
    }

def ts(s):
    if s is None or s <= 0: return "00:00:00,000"
    hours, remainder = divmod(s, 3600)
    minutes, seconds = divmod(remainder, 60)
    ms = math.floor((seconds % 1) * 1000)
    return f"{int(hours):02}:{int(minutes):02}:{int(seconds):02},{ms:03}"

def get_safe_srt_path(inputfile):
    """
    Choose a non-destructive .srt output path.

    First output:
        movie.srt

    Subsequent outputs:
        movie_1.srt
        movie_2.srt
        movie_3.srt
    """
    base_path = os.path.splitext(inputfile)[0]
    candidate = f"{base_path}.srt"

    if not os.path.exists(candidate):
        return candidate

    suffix = 1

    while True:
        candidate = f"{base_path}_{suffix}.srt"

        if not os.path.exists(candidate):
            return candidate

        suffix += 1

def get_wpm_styled(text, duration, C):
    if duration <= 0: return f"{C['YELLOW']}  0{C['RESET']}"
    words = len(text.split())
    wpm = int((words / duration) * 60)
    color = C['YELLOW']
    if wpm < 50: color = C['BLUE']
    elif wpm > 250: color = C['RED']
    elif wpm > 180: color = C['ORANGE']
    return f"{color}{wpm:>3}{C['RESET']}"

def print_live_whisper_text(text, current_colour, colours, duration):
    """
    Print raw Whisper output as a live progress monitor.

    Each Whisper segment becomes one terminal line:
      % [timestamp] raw text (with alternating colours inside the line)
    """
    text = clean_subtitle_text(text)

    if not text:
        return current_colour

    C = colours

    parts = re.split(
        r"([.!?。！？]+(?:\s+|$))",
        text + " "
    )

    for part in parts:
        if not part:
            continue

        print(
            f"{current_colour}{part}{C['RESET']}",
            end="",
            flush=True
        )

        if re.search(r"[.!?。！？]+", part):
            if current_colour == C["WHITE"]:
                current_colour = C["GREY"]
            else:
                current_colour = C["WHITE"]

    # End the segment with a newline so the next %/timestamp starts on a new line.
    print(flush=True)
    return current_colour
    
def clean_subtitle_text(text):
    """
    Normalise translated text before subtitle segmentation.

    This preserves wording while repairing common machine-translation
    typography that would otherwise create quote-only subtitle fragments.
    """
    text = text.replace("\n", " ")

    # Google-style opening/closing quotation marks sometimes arrive as
    # TeX-style paired backticks: ``quoted speech''.
    text = text.replace("``", "“")
    text = text.replace("''", "”")

    # Normalise ordinary Unicode quotation variants.
    text = text.replace("„", "“")
    text = text.replace("‟", "“")
    text = text.replace("‘", "‘")
    text = text.replace("’", "’")

    # Keep closing quotes attached to the preceding terminal punctuation.
    text = re.sub(r"([.!?])\s+([”’])", r"\1\2", text)

    # Eliminate isolated punctuation runs created by translation formatting.
    text = re.sub(r"\s+", " ", text)

    return text.strip()

def has_subtitle_content(text):
    """
    A subtitle must contain speech-like content, not only typography.

    This filters quote-only, full-stop-only and similar residue from a
    machine translator or sentence-splitting edge case.
    """
    return bool(re.search(r"[\w\u3040-\u30ff\u3400-\u9fff]", text))

def repair_orphan_punctuation(lines):
    """
    Attach quote-only and punctuation-only fragments to the preceding line.

    It is deliberately conservative: it only touches a fragment that has no
    letters, digits, CJK characters, or Japanese characters.
    """
    repaired = []

    for line in lines:
        line = line.strip()

        if not line:
            continue

        if not has_subtitle_content(line):
            if repaired:
                repaired[-1] = f"{repaired[-1]}{line}"
            continue

        repaired.append(line)

    return repaired

def split_balanced_lines(text, max_chars=MAX_CHARS_PER_LINE):
    """
    Split translated text into readable subtitle lines.

    The function prefers punctuation and phrase boundaries, then falls back
    to word wrapping. It avoids leaving a tiny final line when possible.
    """
    text = clean_subtitle_text(text)
    if not text:
        return []

    if len(text) <= max_chars:
        return [text]

    # First divide at strong sentence punctuation.
    sentence_parts = re.split(
        r"([.!?。！？]+[”’\"']?)(?:\s+|$)",
        text
    )
    
    sentences = []
    current = ""
    
    for part in sentence_parts:
        if not part:
            continue
    
        if re.fullmatch(r"[.!?。！？]+[”’\"']?", part):
            current += part
            cleaned = current.strip()
    
            if cleaned:
                sentences.append(cleaned)
    
            current = ""
    
        else:
            current += part
    
    if current.strip():
        sentences.append(current.strip())

    if not sentences:
        sentences = [text]

    lines = []

    for sentence in sentences:
        if len(sentence) <= max_chars:
            lines.append(sentence)
            continue

        words = sentence.split()

        # CJK text may not contain spaces. Use character-safe chunks there.
        if len(words) <= 1:
            remaining = sentence
            while len(remaining) > max_chars:
                cut = max_chars

                # Prefer a nearby punctuation or Japanese separator.
                candidates = [
                    remaining.rfind(mark, 0, max_chars + 1)
                    for mark in "、，,；;：:"
                ]
                candidates = [c for c in candidates if c >= max_chars // 2]

                if candidates:
                    cut = max(candidates) + 1

                lines.append(remaining[:cut].strip())
                remaining = remaining[cut:].strip()

            if remaining:
                lines.append(remaining)
            continue

        current = []

        for word in words:
            candidate = " ".join(current + [word])

            if current and len(candidate) > max_chars:
                lines.append(" ".join(current))
                current = [word]
            else:
                current.append(word)

        if current:
            lines.append(" ".join(current))

    # Avoid a very short final line where moving one word improves balance.
    if len(lines) >= 2:
        previous = lines[-2]
        final = lines[-1]

        if len(final) <= 12 and len(previous.split()) >= 3:
            previous_words = previous.split()
            moved = previous_words[-1]
            new_previous = " ".join(previous_words[:-1])
            new_final = f"{moved} {final}"

            if len(new_final) <= max_chars:
                lines[-2] = new_previous
                lines[-1] = new_final

    return repair_orphan_punctuation(lines)



def subtitle_duration_limit(text):
    """
    Return a readable maximum on-screen duration for one subtitle cue.

    Tiny acknowledgements and one-/two-word translations should not hang on
    screen merely because their source translation group covered a long pause.
    """
    text = clean_subtitle_text(text)
    word_count = len(text.split())
    char_count = len(text)

    # One short English word or a compact acknowledgement/question.
    if word_count <= 2 and char_count <= 16:
        return SHORT_CUE_MAX_DURATION

    return MAX_SUBTITLE_DURATION


def allocate_timing(seg_start, seg_end, lines):
    """
    Allocate cue timings across a completed translation group.

    Cues are initially weighted by visible text length, then capped. Any
    unused time remains a silent subtitle gap rather than extending a tiny
    subtitle over an unrelated pause.
    """
    if not lines:
        return []

    available_duration = max(0.05, seg_end - seg_start)
    weights = [max(1, len(line)) for line in lines]
    total_weight = sum(weights)

    proposed = [
        available_duration * weight / total_weight
        for weight in weights
    ]

    durations = []

    for line, candidate in zip(lines, proposed):
        upper_limit = subtitle_duration_limit(line)

        duration = min(candidate, upper_limit)

        # Do not force a long minimum if the source group itself is tiny.
        duration = min(
            duration,
            available_duration
        )

        # Give readable cues a modest floor where possible.
        if available_duration >= MIN_SUBTITLE_DURATION:
            duration = max(
                MIN_SUBTITLE_DURATION,
                duration
            )

        durations.append(duration)

    # If several minimum durations would exceed the source interval, shrink
    # them proportionally so cues never overlap one another.
    total_assigned = sum(durations)

    if total_assigned > available_duration:
        scale = available_duration / total_assigned
        durations = [cue_duration * scale for cue_duration in durations]

    result = []
    current = seg_start

    for line, cue_duration in zip(lines, durations):
        end = min(seg_end, current + cue_duration)

        result.append((current, end, line))
        current = end

    return result


def segment_for_readability(seg_start, seg_end, text):
    """
    Convert a completed translated passage into timed subtitle lines.
    """
    text = clean_subtitle_text(text)

    if not any(c.isalnum() for c in text):
        return []

    lines = split_balanced_lines(text)
    return allocate_timing(seg_start, seg_end, lines)

#MARK DEFAULTS  
TRANSLATION_MAX_SECONDS = 8.0
TRANSLATION_MAX_CHARS = 180
TRANSLATION_MIN_SECONDS = 1.0


def is_strong_source_boundary(text):
    """
    Strong boundary signals in Whisper's source text.

    Japanese terminal punctuation is included, but a boundary is not
    required: the duration and character limits also flush the buffer.
    """
    return bool(re.search(r"[.!?。！？]$", text.strip()))


def build_translation_groups(whisper_segments):
    """
    Merge Whisper segments into clause-sized translation units.

    Each item is:
        (start_time, end_time, combined_source_text, source_segments)
    """
    groups = []
    current = []

    for segment in whisper_segments:
        text = clean_subtitle_text(segment.text)

        if not text:
            continue

        current.append((segment.start, segment.end, text))

        start = current[0][0]
        end = current[-1][1]
        combined = " ".join(item[2] for item in current)

        duration_limit = (end - start) >= TRANSLATION_MAX_SECONDS
        length_limit = len(combined) >= TRANSLATION_MAX_CHARS
        boundary = is_strong_source_boundary(text)

        # Do not flush immediately on a boundary if the unit is only a tiny
        # fragment. This absorbs Whisper's short Japanese chunks.
        useful_boundary = boundary and (
            (end - start) >= TRANSLATION_MIN_SECONDS
            or len(combined) >= 30
        )

        if useful_boundary or duration_limit or length_limit:
            groups.append((start, end, combined, list(current)))
            current = []

    if current:
        groups.append((
            current[0][0],
            current[-1][1],
            " ".join(item[2] for item in current),
            list(current)
        ))

    return groups


def get_punctuation_model():
    if PUNCT_CACHE["instance"] is None:
        PUNCT_CACHE["instance"] = PunctuationModel()

    return PUNCT_CACHE["instance"]


def punctuation_is_suitable(language, text):
    """
    RoBERTa punctuation is most useful on space-delimited languages.

    Japanese, Chinese and Korean are deliberately excluded by default:
    their segmentation requires language-specific handling, and adding
    punctuation is not the same thing as finding subtitle clauses.
    """
    if language in {"ja", "zh", "ko"}:
        return False

    return bool(re.search(r"\s", text))


def punctuate_transcription_segments(segments, language):
    """
    Optional punctuation pass for straight transcription mode.

    The model sees the whole transcript, but timing remains associated with
    the original Whisper segments. This is intentionally conservative.
    """
    raw_segments = []

    for segment in segments:
        text = clean_subtitle_text(segment.text)
        if text:
            raw_segments.append((segment.start, segment.end, text))

    if not raw_segments:
        return []

    full_text = " ".join(item[2] for item in raw_segments)

    if not punctuation_is_suitable(language, full_text):
        return raw_segments

    punct_model = get_punctuation_model()
    punctuated = clean_subtitle_text(
        punct_model.restore_punctuation(full_text)
    )

    punctuated_words = punctuated.split()
    raw_word_count = sum(len(item[2].split()) for item in raw_segments)

    # If the punctuation model has changed the token count substantially,
    # preserve Whisper's original text rather than corrupting alignment.
    if not punctuated_words or abs(len(punctuated_words) - raw_word_count) > 2:
        return raw_segments

    output = []
    cursor = 0

    for start, end, raw_text in raw_segments:
        count = len(raw_text.split())
        words = punctuated_words[cursor:cursor + count]
        cursor += count

        restored = " ".join(words).strip()
        if restored:
            output.append((start, end, restored))
        else:
            output.append((start, end, raw_text))

    return output   
    
def print_help(colours, specs):
    C = colours
    print(f"""
{C['CYAN']}µSubs Adaptive Silicon Edition (Precision Build){C['RESET']}
Hardware: {C['MAGENTA']}{specs['name']}{C['RESET']} | Logic: {C['GREEN']}{specs['threads']} Threads{C['RESET']}
----------------------------------------------------------------------------------------------------
{C['GREEN']}COMMAND LINE ARGUMENTS:{C['RESET']}
  {C['WHITE']}input_files{C['RESET']}        Paths to video/audio files for batch processing.
  {C['WHITE']}--cores [n/max]{C['RESET']}    Explicitly set CPU thread count (e.g., --cores 4).
  {C['WHITE']}--language [code]{C['RESET']} Force source language (e.g. --language ja).
  {C['WHITE']}--force-model [m]{C['RESET']} Override automatic selection.
  {C['WHITE']}--max{C['RESET']}               Alias for --cores max. Run at maximum threads.
  {C['WHITE']}--transcribe{C['RESET']}        Original language only ([file].srt).
  {C['WHITE']}--bilingual{C['RESET']}         English Top / Original Bottom ([file].srt).
  {C['WHITE']}--quiet{C['RESET']}             Suppress per-line terminal output.

{C['YELLOW']}WHISPER MODEL SELECTION TABLE:{C['RESET']}
  {C['WHITE']}MODEL         | VRAM USAGE | SPEED   | ACCURACY NOTES{C['RESET']}
  --------------|------------|---------|--------------------------------------
  tiny / .en    | ~1.0 GB    | 32x     | Lowest accuracy, lightning fast.
  base / .en    | ~1.0 GB    | 16x     | Good for English, weak for others.
  small / .en   | ~2.0 GB    | 6x      | Great balance for clear audio.
  medium / .en  | ~5.0 GB    | 2x      | High fidelity, slower on CPU.
  turbo         | ~6.0 GB    | 8x      | Large-v3 fidelity, highly optimized.
  large-v3      | ~10.0 GB   | 1x      | Maximum accuracy, expensive on CPU.

{C['YELLOW']}TOP 20 LANGUAGE REFERENCE (ISO-639-1):{C['RESET']}
  {C['WHITE']}CODE | LANGUAGE     | CODE | LANGUAGE     | CODE | LANGUAGE     | CODE | LANGUAGE     {C['RESET']}
  -----|--------------|------|--------------|------|--------------|------|--------------
  en   | English      | zh   | Chinese      | hi   | Hindi        | es   | Spanish
  fr   | French       | ar   | Arabic       | bn   | Bengali      | pt   | Portuguese
  ru   | Russian      | ur   | Urdu         | id   | Indonesian   | de   | German
  ja   | Japanese     | pa   | Punjabi      | mr   | Marathi      | te   | Telugu
  tr   | Turkish      | ta   | Tamil        | vi   | Vietnamese   | ko   | Korean

{C['CYAN']}LINGUISTIC ENGINE STANDARDS:{C['RESET']}
  - {C['WHITE']}Audio Logic:{C['RESET']} FFmpeg Reverted Pipeline (16kHz Mono).
  - {C['WHITE']}Silero VAD:{C['RESET']} Min Silence 500ms | Threshold 0.25 (Aggressive splitting).
  - {C['WHITE']}Logic Profile:{C['RESET']} {C['WHITE']}All Cores - 2{C['RESET']} (Default).
  - {C['WHITE']}Power State:{C['RESET']} Auto-engages `caffeinate -i` to prevent idle sleep.
----------------------------------------------------------------------------------------------------
    """)

async def google_worker(
    group,
    src_lang,
    translator,
    colours,
    duration,
    quiet
):
    """
    Translate one context-rich group, then perform subtitle line breaking.

    group is:
        (start, end, source_text, source_segments)
    """
    start, end, source_text, source_segments = group

    if not source_text:
        return []

    C = colours

    try:
        g_res = await translator.translate(
            source_text,
            src=src_lang,
            dest="en"
        )

        translated = clean_subtitle_text(g_res.text)
        chunks = segment_for_readability(start, end, translated)

        output = []

        for chunk_start, chunk_end, chunk_text in chunks:
            output.append({
                "start": chunk_start,
                "end": chunk_end,
                "text": chunk_text,
                "source_segments": source_segments,
            })

            if not quiet and duration > 0:
                print(
                    f"{C['CYAN']}{(chunk_end / duration) * 100:04.1f}%"
                    f"{C['RESET']} [{ts(chunk_start).split(',')[0]}] "
                    f"{get_wpm_styled(chunk_text, chunk_end - chunk_start, C)} "
                    f"{C['YELLOW']}Google: {C['RESET']}"
                    f"{chunk_text[:75]}"
                )

        return output

    except Exception as error:
        print(
            f"{C['RED']}Translation/subtitle processing failed at "
            f"[{ts(start).split(',')[0]}]: "
            f"{type(error).__name__}: {error}"
            f"{C['RESET']}",
            file=sys.stderr
        )
    
        return []
        
def whisper_thread_worker(model, audio_path, lang, result_queue):
    """
    Run Whisper without involving the asyncio event loop per segment.

    queue.Queue is thread-safe and substantially cheaper here than scheduling
    one event-loop callback for every Whisper segment.
    """
    try:
        segments, _ = model.transcribe(
            audio_path,
            language=lang,
            beam_size=5,
            condition_on_previous_text=False,
            vad_filter=True,
            vad_parameters=dict(
                min_speech_duration_ms=250,
                threshold=0.25,
                min_silence_duration_ms=500
            )
        )

        for seg in segments:
            result_queue.put(seg)

    except Exception as error:
        result_queue.put(error)

    finally:
        result_queue.put(None)
        
async def wait_for_whisper_item(result_queue):
    """
    Wait for one ordinary queue item without blocking the asyncio loop.

    The short sleep only affects the progress-display coroutine. It does not
    interrupt or throttle Whisper inference.
    """
    while result_queue.empty():
        await asyncio.sleep(0.05)

    return result_queue.get()

async def process_file(inputfile, index, total, duration, args, colours, specs):
    C = colours
    global MODEL_CACHE, DETECTOR_CACHE
    file_start_perf = time.perf_counter()
    translator = Translator()
    fname = os.path.basename(inputfile)
    temp_wav = f"temp_proc_{index}.wav"
    
    print(f"\n{C['YELLOW']}================================================================================{C['RESET']}")
    print(f"  [File {index}/{total}] {fname} ({ts(duration).split(',')[0]})")
    
    # REVERTED: FFmpeg Audio Extraction for High Fidelity
    subprocess.run(["ffmpeg", "-y", "-i", inputfile, "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", temp_wav], 
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    try:
        if DETECTOR_CACHE["instance"] is None:
            DETECTOR_CACHE["instance"] = WhisperModel("base", device="cpu", compute_type="int8", cpu_threads=4)
        detector = DETECTOR_CACHE["instance"]

        print(f"\n{C['CYAN']}Sample | Offset    | Detected Language      | Certainty{C['RESET']}")
        print(f"{C['WHITE']}-------|-----------|------------------------|----------{C['RESET']}")
        weighted_scores = defaultdict(float)
        for i in range(1, 11):
            offset = duration * ((i-1) * 10 / 100)
            if offset + 5 > duration: offset = max(0, duration - 5)
            _, info = detector.transcribe(temp_wav, clip_timestamps=[offset, offset+5])
            weighted_scores[info.language] += info.language_probability
            l_name = LANG_MAP.get(info.language, info.language.upper())
            print(f"{i :<6} | {ts(offset).split(',')[0] :<9} | {l_name :<22} | {info.language_probability*100:>8.1f}%")
        print(f"{C['WHITE']}-----------------------------------------------------------{C['RESET']}")

        det_lang = args.language or max(weighted_scores, key=weighted_scores.get)
        target_model = args.force_model or ("large-v3" if det_lang in ['ja', 'zh', 'ru', 'ko'] else "turbo")
        
        print(f"{C['GREEN']}Final Source Language Selection: {LANG_MAP.get(det_lang, det_lang.upper())} (Cert: {weighted_scores[det_lang]:.2f}) | Model: {target_model}{C['RESET']}")

        if MODEL_CACHE["name"] != target_model:
            MODEL_CACHE["instance"] = WhisperModel(target_model, device="cpu", compute_type=specs['compute_type'], cpu_threads=specs['threads'])
            MODEL_CACHE["name"] = target_model
        
        model = MODEL_CACHE["instance"]
        mode = "transcribe" if (args.transcribe or det_lang == 'en') else ("bilingual" if args.bilingual else "translate")
        
        result_queue = Queue()
        live_colour = C["WHITE"]
        
        with ThreadPoolExecutor(max_workers=1) as executor:
            whisper_future = executor.submit(
                whisper_thread_worker,
                model,
                temp_wav,
                det_lang,
                result_queue
            )
        
            raw_whisper_segments = []
            seg_count = 0
        
            print(
                f"{C['CYAN']}Initialising Whisper transcription..."
                f"{C['RESET']}",
                end="",
                flush=True
            )
        
            while True:
                item = await wait_for_whisper_item(result_queue)
            
                if item is None:
                    break
            
                if isinstance(item, Exception):
                    raise item
            
                seg = item
                seg_count += 1
                raw_whisper_segments.append(seg)
            
                if seg_count == 1:
                    print(
                        f"\n{C['CYAN']}VAD Analysis Active"
                        f"{C['RESET']}"
                    )
            
                if not args.quiet:
                    percent = (seg.end / duration) * 100 if duration > 0 else 0
            
                    # One formatted write per segment; no flush on every fragment.
                    live_line = (
                        f"{C['CYAN']}{percent:04.1f}%{C['RESET']} "
                        f"[{ts(seg.start).split(',')[0]}] "
                    )
            
                    print(
                        live_line,
                        end="",
                        flush=False
                    )
            
                    live_colour = print_live_whisper_text(
                        seg.text,
                        live_colour,
                        colours,
                        duration
                    )
        
            if mode == "transcribe" and not args.quiet:
                print()
        
        print(
            f"{C['CYAN']}Voice Detection complete: "
            f"{seg_count} segments localized.{C['RESET']}"
        )
        
        # Straight transcription mode:
        # use the RoBERTa pass only where token alignment is dependable.
        if mode == "transcribe":
            # Straight transcription mode:
            # use the RoBERTa pass only where token alignment is dependable.
            whisper_map = punctuate_transcription_segments(
                raw_whisper_segments,
                det_lang
            )
        
            whisper_sorted = sorted(
                whisper_map,
                key=lambda item: item[0]
            )
        
            translated_subtitles = []
        
        else:
            # Translation mode:
            # create all contextual groups before starting translation.
            translation_groups = build_translation_groups(
                raw_whisper_segments
            )
        
            google_tasks = [
                asyncio.create_task(
                    google_worker(
                        group,
                        det_lang,
                        translator,
                        colours,
                        duration,
                        args.quiet
                    )
                )
                for group in translation_groups
            ]
        
            translated_subtitles = []
        
            if google_tasks:
                grouped_results = await asyncio.gather(*google_tasks)
        
                for group_result in grouped_results:
                    translated_subtitles.extend(group_result)
        
            translated_subtitles.sort(
                key=lambda item: item["start"]
            )
            
            if not translated_subtitles:
                raise RuntimeError(
                    "All translation groups failed. "
                    "No subtitle file was written."
                )
        
            # Keep the original Whisper segmentation available for bilingual output.
            whisper_sorted = sorted(
                [
                    (
                        seg.start,
                        seg.end,
                        clean_subtitle_text(seg.text)
                    )
                    for seg in raw_whisper_segments
                    if clean_subtitle_text(seg.text)
                ],
                key=lambda item: item[0]
            )
        
            # For translation mode, whisper_map is not used for the final SRT,
            # but we still define it so later code that references it does not crash.
            whisper_map = None
            
            # Keep the original Whisper segmentation available for bilingual output.
            whisper_sorted = sorted(
                [
                    (
                        seg.start,
                        seg.end,
                        clean_subtitle_text(seg.text)
                    )
                    for seg in raw_whisper_segments
                    if clean_subtitle_text(seg.text)
                ],
                key=lambda item: item[0]
            )
        english_word_count = 0
        output_srt = get_safe_srt_path(inputfile)
        
        print(
            f"{C['GREEN']}Writing subtitles to: "
            f"{os.path.basename(output_srt)}"
            f"{C['RESET']}"
        )
        
        with open(output_srt, "w", encoding="utf-8") as f:
            if mode == "transcribe":
                for i, (s, e, text) in enumerate(whisper_sorted, 1):
                    f.write(
                        f"{i}\n"
                        f"{ts(s)} --> {ts(e)}\n"
                        f"{text}\n\n"
                    )
                    english_word_count += len(text.split())
        
            else:
                for i, item in enumerate(translated_subtitles, 1):
                    gs = item["start"]
                    ge = item["end"]
                    gt = item["text"]
        
                    f.write(
                        f"{i}\n"
                        f"{ts(gs)} --> {ts(ge)}\n"
                        f"{gt}\n"
                    )
        
                    english_word_count += len(gt.split())
        
                    if mode == "bilingual":
                        source_lines = []
        
                        for ws, we, wt in whisper_sorted:
                            overlaps = ws < ge and we > gs
        
                            if overlaps:
                                source_lines.append(wt)
        
                        original = clean_subtitle_text(" ".join(source_lines))
        
                        if original:
                            f.write(f"{original}\n")
        
                    f.write("\n")

    finally:
        if os.path.exists(temp_wav): os.remove(temp_wav)
    
    return {"name": fname, "lang": det_lang, "dur": duration, "proc": time.perf_counter() - file_start_perf, "model": target_model, "lines": (
    len(whisper_sorted)
    if mode == "transcribe"
    else len(translated_subtitles)
), "words": english_word_count}

async def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("inputfiles", nargs="*")
    parser.add_argument("--cores")
    parser.add_argument("--force-model")
    parser.add_argument(
        "-l",
        "--language",
        metavar="LANG",
        help="Force source language, e.g. -l ja or --language fr."
    )
    language_aliases = [
        ("--en", "en", "English"),
        ("--fr", "fr", "French"),
        ("--ja", "ja", "Japanese"),
        ("--zh", "zh", "Chinese"),
        ("--ko", "ko", "Korean"),
        ("--ru", "ru", "Russian"),
        ("--de", "de", "German"),
        ("--hi", "hi", "Hindi"),
        ("--es", "es", "Spanish"),
        ("--pt", "pt", "Portuguese"),
        ("--it", "it", "Italian"),
        ("--nl", "nl", "Dutch"),
        ("--pl", "pl", "Polish"),
        ("--tr", "tr", "Turkish"),
        ("--ar", "ar", "Arabic"),
        ("--vi", "vi", "Vietnamese"),
        ("--id", "id", "Indonesian"),
        ("--uk", "uk", "Ukrainian"),
        ("--sv", "sv", "Swedish"),
        ("--da", "da", "Danish"),
        ("--no", "no", "Norwegian"),
        ("--fi", "fi", "Finnish"),
        ("--cs", "cs", "Czech"),
        ("--ro", "ro", "Romanian"),
        ("--hu", "hu", "Hungarian"),
        ("--el", "el", "Greek"),
        ("--he", "he", "Hebrew"),
        ("--th", "th", "Thai"),
    ]
    for flag, code, language_name in language_aliases:
        parser.add_argument(
            flag,
            dest="language",
            action="store_const",
            const=code,
            help=f"Force {language_name} source language ({code})."
        )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--no-colour", action="store_true")
    parser.add_argument("--max", action="store_true")
    parser.add_argument("--transcribe", action="store_true")
    parser.add_argument("--bilingual", action="store_true")
    args = parser.parse_args()
    
    specs = get_silicon_specs(args)
    colours = get_colours(not args.no_colour)
    
    if not args.inputfiles: 
        print_help(colours, specs)
        sys.exit(0)
    
    # Prevent system sleep during batch
    print(f"\n{colours['CYAN']}Engaging Caffeinate (PID: {os.getpid()}) to prevent system sleep...{colours['RESET']}")
    subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    
    results = []
    for i, f in enumerate(args.inputfiles, 1):
        if os.path.exists(f):
            raw_d = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", f]).decode().strip()
            res = await process_file(f, i, len(args.inputfiles), float(raw_d), args, colours, specs)
            if res: results.append(res)
        
    print(f"\n\n{colours['CYAN']}FINAL BATCH PERFORMANCE AUDIT{colours['RESET']}")
    print("-" * 145)
    print(f"{'Filename' :<80} | {'Model' :<10} | {'Lang' :<5} | {'Lines' :<6} | {'Words' :<6} | {'Speed' :<8}")
    print("-" * 145)
    for r in results:
        speed = r['dur'] / r['proc'] if r['proc'] > 0 else 0
        print(f"{r['name'][:80] :<80} | {r['model'] :<10} | {r['lang'] :<5} | {r['lines'] :<6} | {r['words'] :<6} | {speed:.2f}x")

if __name__ == "__main__":
    asyncio.run(main())