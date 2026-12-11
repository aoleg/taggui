"""
Command-line captioning with the auto-captioner's request path and settings,
without the window.

    python taggui/run_cli.py <folder> [--captions json|txt]
                                     [--sysprompt FILE] [--mainprompt FILE]
                                     [--url URL] [--model NAME] ...

Every image under the folder that is not captioned yet is sent to the
endpoint of `settings.ini` with the prompts of the `prompts` folder.

`--captions json` (the default): the answer is one JSON object in the
MOSS-Image form with `caption.long`, `caption.medium` and `caption.short`;
it is written as `<stem>.json`, with `caption.long` as `<stem>.txt`,
`caption.short` as `<stem>.short` and `caption.medium` as `<stem>.caption`.
An image with a `.json` is captioned.

`--captions txt`: the answer is written as it is to `<stem>.txt`, unchecked.
An image is captioned when it has a `.txt` and the log's last captioning of
it was a `txt` one.

An existing sidecar is copied to `<folder>_backup` before it is overwritten,
once. A run that stops is continued by starting it again: captioned images
are skipped.
"""
import argparse
import csv
import hashlib
import json
import shutil
import signal
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from time import perf_counter
from urllib.parse import urlsplit

from auto_captioning.captioner import (MAX_CONSECUTIVE_SKIPS,
                                       STYLE_SHARES, ImageSkipped,
                                       caption_image, style_for)
from auto_captioning.captioning_model import (CaptioningModel,
                                              REQUEST_TIMEOUT_SECONDS,
                                              make_generation_parameters,
                                              replace_template_variables)
from auto_captioning.json_caption import (clean_text, describe_json_error,
                                          extract_json_object,
                                          get_caption_json_error,
                                          get_sidecar_paths, one_line,
                                          read_text_file,
                                          write_caption_sidecars,
                                          write_text, write_text_sidecar)
from models.image_list_model import get_file_paths, get_image_suffixes
from utils.dataset_tools import BACKUP_MARK, BACKUP_SUFFIX, get_taggui_root
from utils.image import Image
from utils.settings import DEFAULT_SETTINGS, get_settings, get_tag_separator
from utils.utils import pluralize

PROMPTS_DIRNAME = 'prompts'
SYSTEM_PROMPT_FILE_NAME = 'sysprompt.txt'
MAIN_PROMPT_FILE_NAME = 'main_prompt.txt'
SAMPLE_PREFIX = 'sample_'
# An answer that is not a caption object is asked for again, at the same
# image size, up to this many times in all before the image is skipped.
MAX_ANSWER_ATTEMPTS = 3
LOG_DIRNAME = '_caption'
LOG_FILE_NAME = 'log.csv'
LOG_FIELDS = ['time', 'path', 'status', 'captions', 'style', 'attempts',
              'reason', 'seconds', 'model', 'prompts']
# The caption modes; a log row from before the `captions` column is `json`.
CAPTIONS_JSON = 'json'
CAPTIONS_TXT = 'txt'
CAPTION_MODES = (CAPTIONS_JSON, CAPTIONS_TXT)
LOOPBACK_HOSTS = {'localhost', '127.0.0.1', '::1', '[::1]'}


@dataclass
class Run:
    folder: Path
    backup_directory: Path
    captions: str = CAPTIONS_JSON
    model_name: str = ''
    prompts_digest: str = ''
    # The images (relative POSIX paths) an earlier run captioned, from the
    # log: their `.txt` and `.short` are this tool's own output, not
    # originals, so a redo does not back them up.
    captioned_before: set[str] = field(default_factory=set)
    # The caption mode of the last successful captioning of each stem, from
    # the log, by relative POSIX path without the suffix: two images of one
    # stem share their sidecars.
    last_captions: dict[str, str] = field(default_factory=dict)
    done: int = 0
    skipped: list[tuple[Path, str]] = field(default_factory=list)
    retried: int = 0
    seconds: float = 0.0
    stopped_early: bool = False


def parse_arguments(argv) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog='run.bat',
        description='Caption every image under a folder that is not '
                    'captioned yet, with the auto-captioner\'s endpoint and '
                    'the prompts of the prompts folder.')
    parser.add_argument('folder', type=Path,
                        help='the dataset folder, searched with its '
                             'subfolders')
    parser.add_argument('--captions', choices=CAPTION_MODES,
                        default=CAPTIONS_JSON,
                        help='json (default): the answer must be a '
                             'MOSS-Image JSON object; writes <stem>.json, '
                             '<stem>.txt (caption.long), <stem>.short '
                             '(caption.short) and <stem>.caption '
                             '(caption.medium). txt: writes the answer as it '
                             'is to <stem>.txt, unchecked; give a prompt '
                             'that asks for plain text with --mainprompt')
    parser.add_argument('--sysprompt', type=Path, metavar='FILE',
                        help=f'the system prompt file (default '
                             f'{PROMPTS_DIRNAME}/{SYSTEM_PROMPT_FILE_NAME})')
    parser.add_argument('--mainprompt', type=Path, metavar='FILE',
                        help=f'the per-image prompt file (default '
                             f'{PROMPTS_DIRNAME}/{MAIN_PROMPT_FILE_NAME})')
    parser.add_argument('--url', help='the API base URL (default: the '
                                      'setting)')
    parser.add_argument('--api-key', help='the API key (default: the setting)')
    parser.add_argument('--model', help='the model name (default: the '
                                        'setting, else the endpoint\'s model)')
    parser.add_argument('--max-tokens', type=int)
    parser.add_argument('--temperature', type=float)
    parser.add_argument('--top-p', type=float)
    parser.add_argument('--top-k', type=int)
    parser.add_argument('--repetition-penalty', type=float)
    reasoning = parser.add_mutually_exclusive_group()
    reasoning.add_argument('--reasoning', dest='allow_reasoning',
                           action='store_true', default=None,
                           help='let the model reason before it answers')
    reasoning.add_argument('--no-reasoning', dest='allow_reasoning',
                           action='store_false',
                           help='turn reasoning off')
    parser.add_argument('--timeout', type=float, metavar='SECONDS',
                        help=f'how long to wait for one answer (default '
                             f'{REQUEST_TIMEOUT_SECONDS})')
    parser.add_argument('--limit', type=int, metavar='N',
                        help='caption at most N images without a .json')
    parser.add_argument('--dry-run', action='store_true',
                        help='list the work and the first request; send '
                             'nothing, write nothing')
    return parser.parse_args(argv)


def setting(settings, key: str, override, type_):
    if override is not None:
        return override
    return settings.value(key, defaultValue=DEFAULT_SETTINGS[key], type=type_)


def resolve_prompt_file(given: Path | None, file_name: str) -> Path:
    """
    The prompt file to use: the given one, else the private file of the
    prompts folder, else the tracked sample of the same role.
    """
    if given is not None:
        return given
    prompts_directory = get_taggui_root() / PROMPTS_DIRNAME
    private = prompts_directory / file_name
    if private.is_file():
        return private
    return prompts_directory / (SAMPLE_PREFIX + file_name)


def load_prompt(path: Path, required: bool) -> str:
    if not path.is_file():
        if required:
            raise SystemExit(f'The prompt file {path} does not exist.')
        return ''
    try:
        text = read_text_file(path).strip()
    except ValueError as exception:
        raise SystemExit(str(exception))
    if required and not text:
        raise SystemExit(f'The prompt file {path} is empty.')
    return text


def is_loopback(url: str) -> bool:
    host = (urlsplit(url).hostname or '').lower()
    return host in LOOPBACK_HOSTS


def read_record(image_path: Path) -> str:
    """The existing `.txt` of an image, whole, for `{tags}`."""
    text_path = image_path.with_suffix('.txt')
    if not text_path.is_file():
        return ''
    # `errors='replace'` as the image list does when it reads a caption.
    return text_path.read_text(encoding='utf-8', errors='replace').strip()


def list_images(run: Run, settings) -> tuple[list[Path], list[Path]]:
    """The images under the folder: those to caption and those that are
    captioned already in the run's mode, each sorted by path."""
    hide_underscore_folders = settings.value(
        'hide_underscore_folders',
        defaultValue=DEFAULT_SETTINGS['hide_underscore_folders'], type=bool)
    image_suffixes = get_image_suffixes(settings)
    image_paths = sorted(
        path for path in get_file_paths(run.folder, hide_underscore_folders)
        if path.suffix.lower() in image_suffixes)
    to_do = [path for path in image_paths if not is_captioned(run, path)]
    captioned = [path for path in image_paths if is_captioned(run, path)]
    return to_do, captioned


def is_captioned(run: Run, image_path: Path) -> bool:
    """
    Whether an image is done in the run's mode. `json`: it has a `.json`,
    unless a `txt` run captioned it after that (its `.txt` is no longer
    caption.long). `txt`: it has a `.txt` and the last captioning of it was
    a `txt` one; a `.txt` from elsewhere is a reference, not a result.
    """
    json_path, long_path, _, _ = get_sidecar_paths(image_path)
    last = run.last_captions.get(stem_key(run, image_path))
    if run.captions == CAPTIONS_TXT:
        return last == CAPTIONS_TXT and long_path.is_file()
    return json_path.is_file() and last != CAPTIONS_TXT


def stem_key(run: Run, image_path: Path) -> str:
    return image_path.relative_to(run.folder).with_suffix('').as_posix()


def done_label(run: Run) -> str:
    """What marks a captioned image, for the messages."""
    if run.captions == CAPTIONS_TXT:
        return 'a .txt from a --captions txt run'
    return 'a .json'


def files_to_back_up(run: Run, image_path: Path) -> list[Path]:
    _, long_path, short_path, medium_path = get_sidecar_paths(image_path)
    paths = ((long_path,) if run.captions == CAPTIONS_TXT
             else (long_path, short_path, medium_path))
    return [path for path in paths if path.is_file()]


def find_missing_medium(captioned: list[Path]) -> list[tuple[Path, str]]:
    """
    The `.caption` files to write for captioned images that have none: a
    `.json` from before the `.caption` sidecar, or one whose `.caption` was
    deleted. Each comes with `caption.medium` of its `.json`; a `.json` that
    is not a caption object (from another tool) is left alone.
    """
    missing = {}
    for image_path in captioned:
        json_path, _, _, medium_path = get_sidecar_paths(image_path)
        if medium_path in missing or medium_path.is_file():
            continue
        try:
            caption_json = json.loads(read_text_file(json_path))
        except (OSError, ValueError):
            continue
        if get_caption_json_error(caption_json) is None:
            missing[medium_path] = clean_text(
                caption_json['caption']['medium'])
    return list(missing.items())


def write_missing_medium(missing: list[tuple[Path, str]]):
    def write():
        for medium_path, text in missing:
            write_text(medium_path, text)

    write_with_deferred_interrupt(write)


def ensure_backup_directory(run: Run):
    if run.backup_directory.is_dir():
        return
    run.backup_directory.mkdir(parents=True)
    (run.backup_directory / BACKUP_MARK).write_text(
        json.dumps({'made_by': 'taggui', 'kind': 'backup',
                    'dataset': run.folder.name}) + '\n', encoding='utf-8')


def get_log_path(run: Run) -> Path:
    return run.backup_directory / LOG_DIRNAME / LOG_FILE_NAME


def read_log(run: Run):
    """
    Fill `run.captioned_before` and `run.last_captions` from the log: the
    images an earlier run captioned, and the mode of the last captioning of
    each.
    """
    log_path = get_log_path(run)
    if not log_path.is_file():
        return
    with open(log_path, encoding='utf-8-sig', newline='') as log_file:
        for row in csv.DictReader(log_file):
            if row.get('status') != 'ok':
                continue
            run.captioned_before.add(row['path'])
            key = PurePosixPath(row['path']).with_suffix('').as_posix()
            run.last_captions[key] = row.get('captions') or CAPTIONS_JSON


def upgrade_log(log_path: Path):
    """
    Rewrite a log from before the `captions` column with today's columns;
    its rows were all `json` runs.
    """
    with open(log_path, encoding='utf-8-sig', newline='') as log_file:
        reader = csv.DictReader(log_file)
        if 'captions' in (reader.fieldnames or []):
            return
        rows = list(reader)
    for row in rows:
        row['captions'] = CAPTIONS_JSON
    with open(log_path, 'w', encoding='utf-8-sig', newline='') as log_file:
        writer = csv.DictWriter(log_file, fieldnames=LOG_FIELDS,
                                extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def back_up(run: Run, image_path: Path) -> list[Path]:
    """
    Copy the sidecars of an image that are about to be overwritten to
    `<folder>_backup/<same relative path>`. A backup that exists is kept: it
    is the untouched original. An image this tool captioned before (redone,
    or captioned again in the other mode) is not backed up: its files are
    this tool's output, and the original, if there was one, is in the backup
    folder already. Returns the paths copied.
    """
    copied = []
    if image_path.relative_to(run.folder).as_posix() in run.captioned_before:
        return copied
    for path in files_to_back_up(run, image_path):
        destination = run.backup_directory / path.relative_to(run.folder)
        if destination.is_file():
            continue
        ensure_backup_directory(run)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        copied.append(destination)
    return copied


def write_log_rows(run: Run, rows: list[dict]):
    ensure_backup_directory(run)
    log_path = get_log_path(run)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not log_path.is_file() or log_path.stat().st_size == 0
    if not is_new:
        upgrade_log(log_path)
    # A BOM on a new file, so that Excel shows Cyrillic.
    with open(log_path, 'a', encoding='utf-8-sig' if is_new else 'utf-8',
              newline='') as log_file:
        writer = csv.DictWriter(log_file, fieldnames=LOG_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


def log_row(run: Run, image_path: Path, status: str, style: str,
            attempts: int, reason: str, seconds: float) -> dict:
    return {'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'path': image_path.relative_to(run.folder).as_posix(),
            'status': status, 'captions': run.captions, 'style': style,
            'attempts': attempts,
            'reason': reason, 'seconds': f'{seconds:.1f}',
            'model': run.model_name, 'prompts': run.prompts_digest}


def write_with_deferred_interrupt(write):
    """
    Run the sidecar writes with Ctrl+C held off until they are done, so that
    an image is written whole or not at all; the interrupt is raised after.
    """
    interrupted = []
    previous_handler = signal.signal(
        signal.SIGINT, lambda *_: interrupted.append(True))
    try:
        write()
    finally:
        signal.signal(signal.SIGINT, previous_handler)
    if interrupted:
        raise KeyboardInterrupt


def caption_one(run: Run, model: CaptioningModel, image_path: Path,
                prompt: str, index: int, total: int) -> bool | None:
    """
    Caption one image and write its sidecars. Returns `True` when the image
    was done, `False` when the endpoint or its answers failed it, and `None`
    when the image itself is missing or unreadable (a skip that does not
    count towards stopping the run). A skip is recorded in `run.skipped`
    with its reason.
    """
    start_time = perf_counter()
    style = style_for(image_path.stem)
    record = read_record(image_path)
    image = Image(image_path, dimensions=None,
                  tags=[record] if record else [])
    image_prompt = replace_template_variables(prompt, image,
                                              {'style': style})
    relative_path = image_path.relative_to(run.folder).as_posix()
    reason = ''
    is_endpoint_failure = True
    # The JSON object (`json`) or the answer (`txt`) to write.
    result = None
    attempts = 0
    for attempts in range(1, MAX_ANSWER_ATTEMPTS + 1):
        try:
            answer = caption_image(model, image, image_prompt)
        except ImageSkipped as skip:
            reason = str(skip)
            is_endpoint_failure = skip.is_endpoint_failure
            break
        if run.captions == CAPTIONS_TXT:
            # Unchecked, but an empty answer is no caption.
            if answer.strip():
                result = answer
                break
            reason = 'the answer is empty'
        else:
            caption_json = extract_json_object(answer)
            reason = get_caption_json_error(caption_json) or ''
            if not reason:
                result = caption_json
                break
            if caption_json is None:
                reason = f'{reason}: {describe_json_error(answer)}'
            reason = f'{reason}; answer: {" ".join(answer.split())[:200]}'
        if attempts < MAX_ANSWER_ATTEMPTS:
            run.retried += 1
            print(f'Asking again for {image_path.name}: {reason}')
    seconds = perf_counter() - start_time
    run.seconds += seconds
    if result is None:
        run.skipped.append((image_path, reason))
        print(f'[{index:>{len(str(total))}}/{total}] {relative_path}: skipped, '
              f'{reason}')
        write_log_rows(run, [log_row(run, image_path, 'skipped', style,
                                     attempts, reason, seconds)])
        return False if is_endpoint_failure else None

    def write():
        copied = back_up(run, image_path)
        if run.captions == CAPTIONS_TXT:
            write_text_sidecar(image_path, result)
        else:
            write_caption_sidecars(image_path, result)
        # In `txt` mode the log row is what marks the image as done, so it
        # is written with the sidecar, under the same deferred interrupt.
        write_log_rows(run, [log_row(run, image_path, 'ok', style, attempts,
                                     '', seconds)])
        for path in copied:
            print(f'    backed up {path.name} to {path.parent}')

    write_with_deferred_interrupt(write)
    run.done += 1
    run.captioned_before.add(relative_path)
    run.last_captions[stem_key(run, image_path)] = run.captions
    if run.captions == CAPTIONS_TXT:
        shown, details = one_line(result)[:200], f'{seconds:.1f} s'
    else:
        shown = one_line(result['caption']['short'])
        details = f'{seconds:.1f} s, {style}'
    print(f'[{index:>{len(str(total))}}/{total}] {relative_path} '
          f'({details}): {shown}')
    return True


def print_summary(run: Run, to_do_count: int):
    remaining = len(list_images(run, get_settings())[0])
    if run.done:
        print(f'Captioned {run.done} {pluralize("image", run.done)} in '
              f'{run.seconds:.0f} s ({run.seconds / run.done:.1f} s/image)'
              f'{f", {run.retried} answers asked again" if run.retried else ""}'
              '.')
    if run.skipped:
        print(f'Skipped {len(run.skipped)} '
              f'{pluralize("image", len(run.skipped))}:')
        for path, reason in run.skipped:
            print(f'  {path.relative_to(run.folder).as_posix()}: {reason}')
    if run.stopped_early:
        print('The run stopped early.')
    if remaining:
        print(f'{remaining} {pluralize("image", remaining)} under {run.folder} '
              f'still {"has" if remaining == 1 else "have"} no '
              f'{done_label(run)[2:]}. Run the same command again to '
              f'continue.')
    elif to_do_count:
        print(f'Every image under {run.folder} has {done_label(run)}.')


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        # Captions hold any alphabet; the Windows console may not.
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    args = parse_arguments(argv)
    folder = args.folder.expanduser().resolve()
    if not folder.is_dir():
        raise SystemExit(f'{folder} is not a folder.')
    if not folder.name:
        raise SystemExit('Give a folder, not a drive root: the backups go to '
                         'a folder next to it.')
    settings = get_settings()

    system_prompt_path = resolve_prompt_file(args.sysprompt,
                                             SYSTEM_PROMPT_FILE_NAME)
    main_prompt_path = resolve_prompt_file(args.mainprompt,
                                           MAIN_PROMPT_FILE_NAME)
    system_prompt = load_prompt(system_prompt_path, required=False)
    main_prompt = load_prompt(main_prompt_path, required=True)
    prompts_digest = hashlib.sha256(
        (system_prompt + '\n' + main_prompt).encode('utf-8')).hexdigest()[:12]

    base_url = setting(settings, 'api_base_url', args.url, str)
    allow_reasoning = setting(settings, 'allow_reasoning',
                              args.allow_reasoning, bool)
    max_tokens = setting(settings, 'max_tokens', args.max_tokens, int)
    caption_settings = {
        'base_url': base_url,
        'api_key': setting(settings, 'api_key', args.api_key, str),
        'model': setting(settings, 'api_model', args.model, str),
        'system_prompt': system_prompt,
        'prompt': main_prompt,
        'caption_start': '',
        'remove_tag_separators': False,
        'request_timeout': args.timeout or REQUEST_TIMEOUT_SECONDS,
        'generation_parameters': make_generation_parameters(
            max_tokens=max_tokens,
            temperature=setting(settings, 'temperature', args.temperature,
                                float),
            top_p=setting(settings, 'top_p', args.top_p, float),
            top_k=setting(settings, 'top_k', args.top_k, int),
            repetition_penalty=setting(settings, 'repetition_penalty',
                                       args.repetition_penalty, float),
            allow_reasoning=allow_reasoning)
    }
    model = CaptioningModel(caption_settings, get_tag_separator())
    error_message = model.get_error_message()
    if error_message:
        raise SystemExit(error_message)

    run = Run(folder=folder,
              backup_directory=folder.with_name(folder.name + BACKUP_SUFFIX),
              captions=args.captions, prompts_digest=prompts_digest)
    read_log(run)
    to_do, captioned = list_images(run, settings)
    if args.limit is not None:
        to_do = to_do[:max(args.limit, 0)]
    print(f'{len(to_do) + len(captioned)} images under {folder}, '
          f'{len(captioned)} with {done_label(run)} already, {len(to_do)} to '
          f'do'
          f'{f" (limited to {args.limit})" if args.limit is not None else ""}'
          '.')
    if run.captions == CAPTIONS_TXT:
        print('Captions: txt, the answer is written to <stem>.txt unchecked.')
    else:
        print('Captions: json, written to <stem>.json, .txt (long), .short '
              'and .caption (medium).')
    print(f'Endpoint {base_url}, reasoning '
          f'{"on" if allow_reasoning else "off"}, {max_tokens} max tokens, '
          f'{caption_settings["request_timeout"]:.0f} s timeout.')
    print(f'System prompt: {system_prompt_path if system_prompt else "none"}')
    print(f'Main prompt: {main_prompt_path} (prompts {prompts_digest})')
    if run.captions == CAPTIONS_JSON or '{style}' in main_prompt:
        shares = ', '.join(f'{letter} {share}%'
                           for letter, share in STYLE_SHARES)
        print(f'Short caption styles: {shares}.')
    if not is_loopback(base_url):
        print(f'The images are sent to {urlsplit(base_url).hostname}, which '
              f'is not this computer.')
    if run.captions == CAPTIONS_JSON:
        missing_medium = find_missing_medium(captioned)
        if missing_medium:
            count = len(missing_medium)
            if args.dry_run:
                print(f'{count} {pluralize("image", count)} with a .json '
                      f'but no .caption would get one, from caption.medium.')
            else:
                write_missing_medium(missing_medium)
                print(f'Wrote {count} .caption {pluralize("file", count)} '
                      f'from caption.medium of the existing .json.')
    if not to_do:
        print('Nothing to do.')
        return 0

    if args.dry_run:
        # Two images of one stem share their sidecars: list each file once.
        to_back_up = list(dict.fromkeys(
            path for image_path in to_do
            if image_path.relative_to(folder).as_posix()
            not in run.captioned_before
            for path in files_to_back_up(run, image_path)
            if not (run.backup_directory
                    / path.relative_to(folder)).is_file()))
        print(f'{len(to_back_up)} {pluralize("file", len(to_back_up))} would '
              f'be backed up to {run.backup_directory}.')
        for path in to_back_up[:20]:
            print(f'  {path.relative_to(folder).as_posix()}')
        if len(to_back_up) > 20:
            print(f'  ... and {len(to_back_up) - 20} more')
        first = to_do[0]
        record = read_record(first)
        image = Image(first, dimensions=None, tags=[record] if record else [])
        print(f'\nThe first request, for {first.relative_to(folder).as_posix()}'
              f' (style {style_for(first.stem)}):\n')
        print(replace_template_variables(main_prompt, image,
                                         {'style': style_for(first.stem)}))
        return 0

    try:
        run.model_name = model.load_processor_and_model()
    except RuntimeError as exception:
        raise SystemExit(str(exception))
    consecutive_skips = 0
    try:
        for index, image_path in enumerate(to_do, 1):
            if is_captioned(run, image_path):
                # Another image of the same stem was captioned before it.
                print(f'[{index}/{len(to_do)}] '
                      f'{image_path.relative_to(folder).as_posix()}: '
                      f'{done_label(run)} exists now, skipped')
                continue
            result = caption_one(run, model, image_path, main_prompt, index,
                                 len(to_do))
            if result:
                consecutive_skips = 0
            elif result is False:
                consecutive_skips += 1
                if consecutive_skips >= MAX_CONSECUTIVE_SKIPS:
                    print(f'Stopped because {MAX_CONSECUTIVE_SKIPS} images in '
                          f'a row were skipped: the endpoint or the prompt is '
                          f'the likely problem.')
                    run.stopped_early = True
                    break
    except KeyboardInterrupt:
        print('\nInterrupted.')
        run.stopped_early = True
    print_summary(run, len(to_do))
    return 0 if not run.skipped and not run.stopped_early else 1


if __name__ == '__main__':
    sys.exit(main())
