"""Command line: parse options, pick a profile, assemble the app."""
import argparse
import sys
import wave
from dataclasses import replace

from .events import Settings
from .languages import flores
from .profiles import PROFILES, as_dict, with_overrides


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python -m live_translate",
                                     description="Live subtitles for any audio playing on this PC")
    parser.add_argument("--profile", default="auto", choices=["auto", *sorted(PROFILES)],
                        help="Hardware profile (default: auto, chosen from detected hardware)")
    parser.add_argument("--show-hardware", action="store_true",
                        help="Print detected accelerators and the profile auto would choose, then exit")
    parser.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE",
                        help="Override a profile field, e.g. --set asr_model=small "
                             "--set segmenter.silence_ms=500 (repeatable)")
    parser.add_argument("--src", default=None, help="Source language (default: detect per phrase)")
    parser.add_argument("--tgt", default="ru", help="Target language (default: ru)")
    parser.add_argument("--headless", action="store_true", help="No window: print final subtitles")
    parser.add_argument("--srt", metavar="FILE", help="Also write final subtitles to a new .srt file")
    parser.add_argument("--srt-text", default="translation", choices=("translation", "source", "both"),
                        help="What the .srt contains (default: translation)")
    parser.add_argument("--obs", nargs="?", type=int, const=8765, metavar="PORT",
                        help="Serve subtitles as a web page for an OBS browser source "
                             "(default port 8765, localhost only)")
    parser.add_argument("--metrics", metavar="DIR", help="Record timings, resources and final texts to DIR")
    parser.add_argument("--show-profile", action="store_true", help="Print the effective profile and exit")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--out-device", help="System audio of this output device instead of the default one")
    source.add_argument("--input-device", metavar="NAME",
                        help="Capture a microphone or virtual device (BlackHole, VB-CABLE) instead of "
                             "system audio; 'default' follows the default input")
    source.add_argument("--audio-file", help="Read a PCM16 mono 16 kHz WAV instead of system audio")
    source.add_argument("--list-devices", action="store_true", help="List capture devices and exit")
    parser.add_argument("--fast", action="store_true",
                        help="With --audio-file: read as fast as possible instead of in real time. "
                             "Drafts are disabled; use it to measure final quality quickly")
    return parser.parse_args(argv)


def resolve_profile_name(args, detect=None) -> str:
    """'auto' -> a profile for this hardware; anything else as given."""
    if args.profile != "auto":
        return args.profile
    from .hardware import choose_profile, detect as detect_hardware
    name, reason = choose_profile((detect or detect_hardware)())
    print(f"[hardware] {reason} -> profile {name}")
    return name


def build_profile(args, detect=None):
    profile = with_overrides(PROFILES[resolve_profile_name(args, detect)], args.set)
    if args.fast:
        profile = replace(profile, segmenter=replace(profile.segmenter, draft_every_ms=0),
                          max_final_lag_s=1e9)
    return profile


def make_source(args):
    """The one place that picks where audio comes from."""
    if args.audio_file:
        from .audio.file import FileAudioSource
        return FileAudioSource(args.audio_file, realtime=not args.fast)
    from .audio import capture
    if args.input_device:
        return capture.input_device(None if args.input_device == "default" else args.input_device)
    return capture.system_audio(args.out_device)


def make_sinks(args) -> list:
    """Extra outputs. Created before models load so a bad path or busy port fails fast."""
    sinks = []
    if args.srt:
        from .sinks.srt import SrtWriter
        sinks.append(SrtWriter(args.srt, text=args.srt_text))
    if args.obs is not None:
        from .sinks.obs import ObsServer
        sinks.append(ObsServer(port=args.obs))
    return sinks


def make_recognizer(profile):
    from .asr.whisper import WhisperRecognizer
    return WhisperRecognizer(model=profile.asr_model, device=profile.asr_device,
                             compute_type=profile.asr_compute_type, beam_size=profile.asr_beam,
                             draft_beam_size=profile.asr_draft_beam, cpu_threads=profile.asr_cpu_threads)


def make_translator(profile):
    if profile.mt == "llm":
        from .mt.llm import LlmTranslator
        return LlmTranslator(profile.mt_model, device=profile.mt_device, context_sentences=profile.mt_context,
                             threads=profile.mt_cpu_threads if profile.mt_device == "cpu" else 0)
    if profile.mt == "opus":
        from .mt.opus import OpusTranslator
        return OpusTranslator(profile.mt_model, device=profile.mt_device, compute_type=profile.mt_compute_type,
                              beam_size=profile.mt_beam, cpu_threads=profile.mt_cpu_threads)
    from .mt.nllb import NllbTranslator
    return NllbTranslator(profile.mt_model, device=profile.mt_device, compute_type=profile.mt_compute_type,
                          beam_size=profile.mt_beam, cpu_threads=profile.mt_cpu_threads)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        # A Windows console code page cannot print every language; never crash on it.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = parse_args(argv)
    if args.list_devices:
        from .audio.capture import print_devices
        print_devices()
        return 0
    if args.show_hardware:
        from .hardware import choose_profile, describe, detect
        hardware = detect()
        name, reason = choose_profile(hardware)
        print(describe(hardware))
        print(f"\nauto profile: {name} ({reason})")
        return 0
    for name, code in (("--tgt", args.tgt), ("--src", args.src)):
        if code and flores(code) is None:
            print(f"Unsupported language for {name}: {code}", file=sys.stderr)
            return 2
    if args.fast and not args.audio_file:
        print("--fast needs --audio-file", file=sys.stderr)
        return 2
    try:
        profile = build_profile(args)
    except ValueError as exc:
        print(f"Invalid profile setting: {exc}", file=sys.stderr)
        return 2
    if args.show_profile:
        import json
        print(json.dumps(as_dict(profile), indent=2))
        return 0

    try:
        source = make_source(args)
    except (OSError, ValueError, RuntimeError, wave.Error, EOFError) as exc:
        print(f"Invalid audio source: {exc}", file=sys.stderr)
        return 2

    try:
        sinks = make_sinks(args)
    except FileExistsError:
        print(f"{args.srt} already exists; choose a new file name", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"Cannot open an output: {exc}", file=sys.stderr)
        return 2

    metrics = None
    if args.metrics:
        from .metrics.recorder import Recorder, environment, file_sha256
        metadata = {"profile": as_dict(profile), "source_language": args.src, "target_language": args.tgt,
                    "audio_file": args.audio_file, "realtime": not args.fast,
                    "audio_sha256": file_sha256(args.audio_file) if args.audio_file else None,
                    "out_device": args.out_device, "input_device": args.input_device,
                    "headless": args.headless, **environment()}
        try:
            metrics = Recorder(args.metrics, metadata)
        except OSError as exc:
            print(f"Cannot create metrics run: {exc} (use a new directory)", file=sys.stderr)
            return 2

    if args.headless:
        from .ui.console import ConsoleOutput
        output = ConsoleOutput()
    else:
        from .ui.overlay import SubtitleOverlay
        output = SubtitleOverlay(source=args.src, target=args.tgt)

    from .app import App
    app = App(profile, source, output, Settings(args.src, args.tgt),
              recognizer_factory=lambda: make_recognizer(profile),
              translator_factory=lambda: make_translator(profile), metrics=metrics, sinks=sinks)
    print(f"[profile] {profile.name}  mode={profile.mode}  asr={profile.asr_model}  mt={profile.mt}")
    app.run()
    return 0 if app.completed.is_set() or not args.audio_file else 1
