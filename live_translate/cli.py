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
    parser.add_argument("--profile", default="desktop-gpu", choices=sorted(PROFILES),
                        help="Hardware profile (default: desktop-gpu)")
    parser.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE",
                        help="Override a profile field, e.g. --set asr_model=small "
                             "--set segmenter.silence_ms=500 (repeatable)")
    parser.add_argument("--src", default=None, help="Source language (default: detect per phrase)")
    parser.add_argument("--tgt", default="ru", help="Target language (default: ru)")
    parser.add_argument("--headless", action="store_true", help="No window: print final subtitles")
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


def build_profile(args):
    profile = with_overrides(PROFILES[args.profile], args.set)
    if args.fast:
        profile = replace(profile, segmenter=replace(profile.segmenter, draft_every_ms=0),
                          max_final_lag_s=1e9)
    return profile


def make_source(args):
    """The one place that picks where audio comes from."""
    from .audio.sources import FileAudioSource
    if args.audio_file:
        return FileAudioSource(args.audio_file, realtime=not args.fast)
    from .audio.capture import InputDeviceSource, SystemAudioSource
    if args.input_device:
        return InputDeviceSource(None if args.input_device == "default" else args.input_device)
    return SystemAudioSource(device_name=args.out_device)


def make_recognizer(profile):
    from .asr.whisper import WhisperRecognizer
    return WhisperRecognizer(model=profile.asr_model, device=profile.asr_device,
                             compute_type=profile.asr_compute_type, beam_size=profile.asr_beam,
                             draft_beam_size=profile.asr_draft_beam, cpu_threads=profile.asr_cpu_threads)


def make_translator(profile):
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
        from .audio.capture import list_devices
        list_devices()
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
              translator_factory=lambda: make_translator(profile), metrics=metrics)
    print(f"[profile] {profile.name}  mode={profile.mode}  asr={profile.asr_model}  mt={profile.mt}")
    app.run()
    return 0 if app.completed.is_set() or not args.audio_file else 1
