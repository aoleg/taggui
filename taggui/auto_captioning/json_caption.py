"""
The JSON caption of the command-line captioner: one object per image in the
MOSS-Image form (`caption.long`, `caption.medium`, `caption.short`, plus
`watermark` and `borders`), found in a model's answer, checked, and written
as four sidecars: `<stem>.json` (the whole object), `<stem>.txt`
(caption.long), `<stem>.short` (caption.short, one line) and
`<stem>.caption` (caption.medium). The plain-text mode writes the answer
alone, as `<stem>.txt`.
"""
import codecs
import json
import re
from pathlib import Path

CAPTION_FIELDS = ('long', 'medium', 'short')
JSON_SUFFIX = '.json'
LONG_SUFFIX = '.txt'
SHORT_SUFFIX = '.short'
MEDIUM_SUFFIX = '.caption'


def read_text_file(path: Path) -> str:
    """
    Read a prompt or caption file: UTF-16 with a BOM (what Notepad calls
    "Unicode") or UTF-8 with or without a BOM. Line ends become LF. Raises
    `ValueError` for any other encoding, so that a garbled prompt never
    reaches the model.
    """
    data = path.read_bytes()
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        text = data.decode('utf-16')
    else:
        try:
            text = data.decode('utf-8-sig')
        except UnicodeDecodeError:
            raise ValueError(f'{path} is neither UTF-8 nor UTF-16 with a '
                             f'BOM. Save it as UTF-8.')
    if '\x00' in text:
        # UTF-16 without a BOM, read as UTF-8 by luck.
        raise ValueError(f'{path} holds null characters: it is UTF-16 '
                         f'without a BOM. Save it as UTF-8.')
    return text.replace('\r\n', '\n').replace('\r', '\n')


def remove_trailing_commas(text: str) -> str:
    """
    Remove a comma that comes right before a closing brace or bracket,
    outside of strings: the one JSON fault a captioning model makes often
    (`"short": "...",\\n  }`). Strings are tracked so that a comma inside a
    caption is never touched.
    """
    result = []
    in_string = False
    i = 0
    while i < len(text):
        character = text[i]
        if in_string:
            result.append(character)
            if character == '\\' and i + 1 < len(text):
                result.append(text[i + 1])
                i += 1
            elif character == '"':
                in_string = False
        elif character == '"':
            in_string = True
            result.append(character)
        elif character == ',':
            following = re.match(r'\s*[}\]]', text[i + 1:])
            if following is None:
                result.append(character)
        else:
            result.append(character)
        i += 1
    return ''.join(result)


def extract_json_object(text: str) -> dict | None:
    """
    The first JSON object in a model's answer. Code fences and any text
    around the object are skipped by trying to decode from every `{`. An
    answer that strict JSON rejects gets a second pass with the usual model
    faults repaired: trailing commas removed, control characters (a line
    break inside a caption) allowed.
    """
    for candidate, strict in ((text, True),
                              (remove_trailing_commas(text), False)):
        decoder = json.JSONDecoder(strict=strict)
        for match in re.finditer(r'{', candidate):
            try:
                value, _ = decoder.raw_decode(candidate, match.start())
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
    return None


def describe_json_error(text: str) -> str:
    """
    Why no JSON object could be read from an answer, for the log: the
    decoder's message and position for the first `{`, after the repairs.
    """
    candidate = remove_trailing_commas(text)
    start = candidate.find('{')
    if start < 0:
        return 'the answer has no "{"'
    try:
        json.JSONDecoder(strict=False).raw_decode(candidate, start)
    except json.JSONDecodeError as error:
        return f'{error.msg} at character {error.pos} of the answer'
    return 'the first JSON value is not an object'


def get_caption_json_error(caption_json) -> str | None:
    """
    Why an answer is not a usable caption object, or `None` when it is: it
    must have a `caption` object whose `long`, `medium` and `short` are
    non-empty strings. The other fields are kept as they are.
    """
    if not isinstance(caption_json, dict):
        return 'no JSON object'
    caption = caption_json.get('caption')
    if not isinstance(caption, dict):
        return '"caption" is missing or is not an object'
    for field in CAPTION_FIELDS:
        value = caption.get(field)
        if not isinstance(value, str):
            return f'"caption.{field}" is missing or is not a string'
        if not value.strip():
            return f'"caption.{field}" is empty'
    return None


def one_line(text: str) -> str:
    return ' '.join(text.split())


def get_sidecar_paths(image_path: Path) -> tuple[Path, Path, Path, Path]:
    """The `.json`, `.txt`, `.short` and `.caption` sidecars of an image."""
    return (image_path.with_suffix(JSON_SUFFIX),
            image_path.with_suffix(LONG_SUFFIX),
            image_path.with_suffix(SHORT_SUFFIX),
            image_path.with_suffix(MEDIUM_SUFFIX))


def clean_text(text: str) -> str:
    """A caption as it is written: no outer whitespace, LF line ends."""
    return text.strip().replace('\r\n', '\n').replace('\r', '\n')


def write_text(path: Path, text: str):
    # `newline=''` keeps the LF line ends on Windows.
    with open(path, 'w', encoding='utf-8', newline='') as file:
        file.write(text)


def write_caption_sidecars(image_path: Path, caption_json: dict):
    """
    Write the four sidecars of an image, the `.json` last: it marks the
    image as done, so a run that is killed between the writes leaves no
    `.json` and does the image again.
    """
    json_path, long_path, short_path, medium_path = get_sidecar_paths(
        image_path)
    caption = caption_json['caption']
    write_text(long_path, clean_text(caption['long']))
    write_text(short_path, one_line(caption['short']))
    write_text(medium_path, clean_text(caption['medium']))
    write_text(json_path,
               json.dumps(caption_json, ensure_ascii=False, indent=2) + '\n')


def write_text_sidecar(image_path: Path, answer: str):
    """Write a model's answer, as it is, as the `.txt` of an image."""
    write_text(image_path.with_suffix(LONG_SUFFIX), clean_text(answer))
