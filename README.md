# TagGUI

<img src='images/icon.png' alt='TagGUI icon' width='128'>

Cross-platform desktop application for quickly adding and editing image tags
and captions, aimed towards creators of image datasets for generative AI
models.

<img src='images/screenshot-v1.25.0.png' alt='TagGUI screenshot' width='100%'>

## Features

- Keyboard-friendly interface for fast tagging
- Tag autocomplete based on your own most-used tags
- Automatic caption generation via any OpenAI-compatible vision API
  (llama.cpp server, koboldcpp, etc.)
- Batch tag operations for renaming, deleting, and sorting tags
- Advanced image list filtering
- Dataset repair from the `Dataset Tools` dock: border removal, watermark
  removal, subject cropping, JPEG cleanup and face masks, run by
  [dataset_tools](https://github.com/aoleg/dataset_tools) in its own
  environment, with preview and undo

## Installation

The easiest way to use the application is to download the latest release from
the [releases page](https://www.github.com/jhc13/taggui/releases).
Choose the appropriate file for your operating system, extract it wherever you
want, and run the executable file inside.
You may have to install [7-Zip](https://www.7-zip.org/download.html) to
extract the files if you don't have it on your system.

- macOS users: There is no macOS release because it requires a device running
  the OS, and I do not have one. You can still install and run the program
  manually (see below).
- Linux users: You may need to install `libxcb-cursor0`.
  (See [this Stack Overflow answer](https://stackoverflow.com/a/75941575).)

Alternatively, you can install manually by cloning this repository and
installing the dependencies in `requirements.txt`.
Run `taggui/run_gui.py` to start the program.
Python 3.12 is recommended, but Python 3.11 should also work.

## Usage

Load the directory containing your images by clicking the `Load Directory`
button in the center of the window (or `File` -> `Load Directory`).
Tags are loaded from `.txt` files in the directory with the same names as the
images.
Any changes you make to the tags are also automatically saved to these `.txt`
files.

## Automatic Captioning

<img src='images/auto-captioner-v1.18.0.png' alt='Auto-captioner screenshot' width='100%'>

In addition to manual tagging, you can automatically generate captions for
your images inside TagGUI by sending them to any OpenAI-compatible vision
API. Four backends are supported:

- [llama.cpp server](https://github.com/ggml-org/llama.cpp) (local, single
  model)
- [koboldcpp](https://github.com/LostRuins/koboldcpp) (local, single model)
- [LM Studio](https://lmstudio.ai/) (local, can serve multiple downloaded
  models)
- Cloud (OpenAI-compatible) — any hosted API that speaks the OpenAI chat
  completions format (OpenAI itself, OpenRouter, etc.)

To use the feature, select a `Backend` in the Auto-Captioner pane, set the
`API base URL` (and, for a cloud backend, an `API key`), then click
`Connect` to verify the server is reachable. Select the images you want to
caption in the image list and click `Start Auto-Captioning`.
You can select multiple images to batch generate captions for all of them.

### Captioning parameters

`Backend`/`API base URL`: The address of your captioning server's
OpenAI-compatible API (for example `http://localhost:8080` for llama.cpp
server, `http://localhost:5001` for koboldcpp, `http://localhost:1234` for
LM Studio, or your provider's endpoint for a cloud backend).

`API key`: Only shown for the Cloud backend. Sent as an `Authorization:
Bearer` header; leave it blank if your endpoint doesn't require one. It is
saved in plain text in `settings.ini` alongside the other settings.

`Model`: Only shown for backends that can serve more than one model (LM
Studio and Cloud). llama.cpp server and koboldcpp only ever have one model
loaded, so there is nothing to select for those. Click `Connect` to
populate the dropdown with the models currently available on the server.

Selecting the Cloud backend and starting auto-captioning shows a one-time
warning per session that your images will be uploaded to a third-party
server; you must check the consent box to proceed.

`System prompt`: Instructions given to the model that apply to every image,
independent of the per-image prompt below.

`Prompt`: Instructions given to the captioning model for each image.
You can use the following template variables to dynamically insert information
about each image into the prompt:

- `{tags}`: The tags of the image, separated by commas.
- `{name}`: The file name of the image without the extension.
- `{directory}` or `{folder}`: The name of the directory containing the image.

Braces around anything else are left as they are, so a JSON schema can be
part of a prompt.

An example prompt using a template variable could be
`Describe the image using the following tags as context: {tags}`.
With this prompt, `{tags}` would be replaced with the existing tags of each
image before the prompt is sent to the model.

`Start caption with`: Generated captions will start with this text. If the
model's response does not already start with it, it is prepended to the
response.

`Remove tag separators in caption`: If checked, tag separators (commas by
default) will be removed from the generated captions.

The advanced settings (`Maximum tokens`, `Temperature`, `Top-p`, `Top-k`,
`Repetition penalty`) are passed directly to the API and control the
model's sampling behavior.

## Command-line Captioning

`run.bat <folder>` captions a dataset without the window, with the endpoint
and sampling settings of the Auto-Captioner and the prompts of the `prompts`
folder. It walks the folder and its subfolders (skipping the folders of the
dataset tools, as the image list does) and sends every image that is not
captioned yet to the model. `--captions` picks what the model answers and
what is written.

`--captions json` (the default): the model answers with one JSON object in
the form of the
[MOSS-Image caption prompt](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md):
`caption.long`, `caption.medium`, `caption.short`, plus `watermark` boxes
and `borders`. An answer without the three captions is asked for again,
three times in all. The run writes four sidecars per image:

- `<stem>.json`: the whole answer. The watermark boxes and the borders live
  only here.
- `<stem>.txt`: `caption.long`.
- `<stem>.short`: `caption.short`, one line.
- `<stem>.caption`: `caption.medium`.

A trainer that reads any caption extension (Ostris AI Toolkit) can train
the same folder with `caption_ext: txt`, `short` or `caption`. An image
with a `.json` is captioned; to redo it, delete its `.json`. A captioned
image that has no `.caption` (captioned before this sidecar existed, or its
`.caption` deleted) gets one from `caption.medium` of its `.json` at the
start of the run, without a request; a `.json` that is not a caption object
is left alone.

`--captions txt`: the model's answer is written as it is to `<stem>.txt`,
without a check of its form (only an empty answer is asked for again). Give
a prompt that asks for plain text with `--mainprompt`. No `.json` is
written, so the log marks the images done: an image is captioned when it
has a `.txt` and its last captioning in the log was a `txt` one. To redo
it, delete its `.txt`. An image captioned in one mode is captioned again by
a run in the other.

An existing sidecar that the run writes (`.txt`, `.short`, `.caption`) is
copied to `<folder>_backup`, next to the dataset folder and under the same
relative path, before it is overwritten. A backup is made once and never
replaced, so it stays the original; the image list's `Undo` restores it. A
run that stops (Ctrl+C, a crash, the server going down) is continued by
starting the same command again: captioned images are skipped. A CSV log of
every image, with the mode, goes to `<folder>_backup\_caption\log.csv`.

```
run.bat D:\photos
run.bat D:\photos --captions txt --mainprompt plain_caption.txt
run.bat D:\photos --dry-run
run.bat D:\photos --limit 10 --reasoning --max-tokens 16384
run.bat D:\photos --sysprompt my_system.txt --mainprompt my_prompt.txt
run.bat D:\photos --url http://192.168.1.20:1234 --model qwen3.5-27b
```

`--dry-run` sends and writes nothing: it prints the counts, the files that
would be backed up and the first request's text. `--limit N` captions at
most N images, for a look at the results before the full run. The other
options (`--url`, `--api-key`, `--model`, `--max-tokens`, `--temperature`,
`--top-p`, `--top-k`, `--repetition-penalty`, `--reasoning` or
`--no-reasoning`, `--timeout`) replace the setting of the same name for the
run. The MOSS-Image guide recommends reasoning on with 16384 maximum tokens,
temperature 1 and top-p 0.95; the run prints what it uses before the first
request.

The prompts are `prompts\sysprompt.txt` and `prompts\main_prompt.txt`, which
are yours and ignored by git; the tracked `sample_` files are used when they
are missing. See [prompts/README.md](prompts/README.md) for the template
variables, including `{style}`, the letter A, B or C drawn per image for
the form of the short caption, and the encodings accepted. `{tags}` carries
the image's existing `.txt` text whole, as the reference caption. Braces
that are not a template variable, such as the JSON schema in a prompt, are
left as they are.

Note that any `<stem>.json` counts as a caption, as it does for the dataset
tools. In a folder where `.json` files mean something else, such as the
record files of a PastVu base, every image is taken as captioned already.

## Dataset Tools

The `Dataset Tools` dock (`View` -> `Dataset Tools`) runs the repair tools of
[dataset_tools](https://github.com/aoleg/dataset_tools) over the loaded
directory: its `pipeline` tool decodes each image once, runs the ticked stages
in memory, and writes it once. TagGUI stays lightweight: the tools run in the
dataset_tools virtual environment as a subprocess, and nothing from them is
imported.

### Setup

Clone dataset_tools next to the TagGUI folder (so that `../dataset_tools`
exists) and run its `install.bat`, or point the `Dataset tools` field of the
dock at the checkout or at its `venv` folder. The dock reports `Ready` when
the interpreter, the pipeline tool and the model libraries are found, and the
reason otherwise.

### Stages

The stages run in this order, each with at most two options:

| stage | what it does |
|---|---|
| Remove borders | cuts frames, thin lines, slanted scan frames and text banners off |
| Remove watermarks | finds watermarks and paints them out, or cuts them off (`Cut off`) |
| Reframe photos of people | crops to the subject (a person or a group, without passers-by) in a training aspect ratio; `Best fit` picks the tightest of seven ratios, `Square` always crops 1:1 and may cut below the hips, `Closest aspect ratio` keeps the photo's own ratio |
| Clean JPEG artifacts | restores images saved below the quality threshold with FBCNN, only where the restoration removes enough damage |
| Face masks | writes a loss mask per image into a `_controls` folder next to it (set AI Toolkit's `mask_path` to that folder; AI Toolkit never trains a `_controls` folder as images), white where the training loss counts and black over the faces; `Include hair` extends the mask upward and `Invert` trains only the faces |

JPEG images are cropped losslessly unless a stage changes their pixels; a
changed image is then written once, as JPEG at quality 97 or as PNG with
`Save changed images as PNG`.

### Preview, Run, Undo

- `Preview` runs the detection passes and draws the previews without changing
  an image. `View` -> `Show Pipeline Preview` (`Ctrl`+`P`) then shows, for
  the current image, the reframe verdict with the numbered people and the
  planned crop, the watermark mask, or the face mask tinted red. The contact
  sheets of the border and cleanup stages open with `Open Border Sheets` and
  `Open Cleanup Sheets`.
- `Run` applies the stages. `In place` writes over the images and copies each
  changed original with its caption to the backup folder first, once per
  image, however many stages change it. The backup folder is
  `<dataset>_backup`, next to the dataset folder and outside it, so a trainer
  that reads every subfolder does not train on the originals. An old `_backup`
  folder inside the dataset is moved there by the next preview or run. `New folder` writes the whole
  dataset, changed and unchanged images with all captions, to the named
  folder (the dataset folder with `_prepared` added, by default) and offers to
  load it. Ticking `Reframe` switches the default to `New folder`.
  The image list and the viewer show the images as they are after a run or an undo.
- `Undo Last Run` returns the images of the last run to their originals.
  Right-clicking images in the image list and choosing `Undo` restores just
  those images; their backup captions are restored too, and when an image had
  no caption before the run but has one now, you are asked whether to delete
  it.
- `Select Changed Images` selects the images the last run changed, or the
  last preview would change, so that `Start Auto-Captioning` captions exactly
  those. Captions are never deleted by a run; a cropped image keeps its
  caption and is captioned again.
- The `Keep`, `Crop` and `Set People` buttons write a reframe correction for
  the current image into `overrides.txt` in the dataset folder. Preview again
  to see the corrected crop; the detections are cached, so this is quick.

`Preview` can run while the auto-captioner is working, because it only reads
the images. `Run` and `Undo` wait for the captioner, and the captioner waits
for them.

`After the run, caption:` chains the auto-captioner to a run. It is `None` by default; with `Changed images` or `All listed images`, the captioner starts on those images when a run finishes, with its own settings and without asking, and a run into a new folder loads that folder first. For the changed images the caption position is `Overwrite all tags` for that run only, because the prompt already feeds the old caption back through `{tags}`; the captioner's own setting is not touched.

The output folders of the tools (`_controls`, the old in-folder `_backup`,
`_duplicates`, `_prep`, `_reframed`, `masks` and the others) and any folder
the tools made next to a dataset (marked by a `_dataset_tools.json` file) are
never shown in the image list. `Hide _ folders in the image list`
also hides every other subfolder whose name starts with an underscore.

## Advanced Image List Filtering

The basic functionality of filtering for images that contain a certain tag is
available by clicking on the tag in the `All Tags` pane.
In addition to this, you can construct more complex filters in
the `Filter Images` box at the top of the `Images` pane.

<details>
<summary>
Click here to see the full documentation for the filter syntax.
</summary>

### Filter criteria

These are the prefixes you can use to specify the filter criteria you want to
apply:

- `tag:`: Images that have the filter term as a tag
    - `tag:cat` will match images with the tag `cat`.
- `caption`: Images that contain the filter term in the caption
    - The caption is the list of tags as a single string, as it appears in the
      `.txt` file.
    - `caption:cat` will match images that have `cat` anywhere in the
      caption. For example, images with the tag `orange cat` or the
      tag `catastrophe`.
- `name`: Images that contain the filter term in the file name
    - `name:cat` will match images such as `cat-1.jpg` or `large_cat.png`.
- `path`: Images that contain the filter term in the full file path
    - `path:cat` will match images such as `C:\Users\cats\dog.jpg` or
      `/home/dogs/cat.jpg`.
- You can also use a filter term with no prefix to filter for images that
  contain the term in either the caption or the file path.
    - `cat` will match images containing `cat` in the caption or file path.

The following are prefixes for numeric filters. The operators `=` (`==` also
works), `!=`, `<`, `>`, `<=`, and `>=` are used to specify the type of
comparison.

- `tags`: Images that have the specified number of tags
    - `tags:=13` will match images that have exactly 13 tags.
    - `tags:!=7` will match images that do not have exactly 7 tags (images with
      less than 7 tags or more than 7 tags).
- `chars`: Images that have the specified number of characters in the caption
    - `chars:<100` will match images that have less than 100 characters in the
      caption.
    - `chars:>=30` will match images that have 30 or more characters in the
      caption.

### Spaces and quotes

If the filter term contains spaces, you must enclose it in quotes (either
single or double quotes).
For example, to find images with the tag `orange cat`, you must
use `tag:"orange cat"` or `tag:'orange cat'`.
If you have both spaces and quotes in the filter term, you can escape the
quotes with backslashes.
For example, you can use `tag:"orange \"cat\""` for the tag `orange "cat"`.
An alternative is to use different types of quotes for the outer and inner
quotes, like so: `tag:'orange "cat"'`.

### Wildcards

You can use the `*` character as a wildcard to match any number of any
characters, and the `?` character to match any single character.
For example, `tag:*cat` will match images with tags like `orange cat`,
`large cat`, and `cat`.

### Combining filters

Logical operators can be used to combine multiple filters:

- `NOT`: Images that do not match the filter
    - `NOT tag:cat` will match images that do not have the tag `cat`.
- `AND`: Images that match both filters before and after the operator
    - `tag:cat AND tag:orange` will match images that have both the tag `cat`
      and the tag `orange`.
- `OR`: Images that match either filter before or after the operator
    - `tag:cat OR tag:dog` will match images that have either the tag `cat` or
      the tag `dog`, or both.

The lowercase versions of these operators will also work: `not`, `and`,
and `or`.

The operator precedence is `NOT` > `AND` > `OR`, so by default, `NOT` will be
evaluated first, then `AND`, then `OR`.
You can use parentheses to change this order.
For example, in `tag:cat AND (tag:orange OR tag:white)`, the `OR` will be
evaluated first, matching images that have the tag `cat` and either the
tag `orange` or the tag `white`.
You can nest parentheses and operators to create arbitrarily complex filters.
</details>

## Controls

- ⭐ Previous / next image: `Ctrl`+`Up` / `Down` (just `Up` / `Down` also works
  in some cases)
- Jump to the first untagged image: `Ctrl`+`J`
- Focus the `Filter Images` box: `Alt`+`F`
- Focus the `Add Tag` box: `Alt`+`A`
- Focus the `Image Tags` list: `Alt`+`I`
- Focus the `Search Tags` box: `Alt`+`S`
- Focus the `Start Auto-Captioning` button: `Alt`+`C`

### Images pane

- First / last image: `Home` / `End`
- Select multiple images: Hold `Ctrl` or `Shift` and click the images
- Select all images: `Ctrl`+`A`
- Invert selection: `Ctrl`+`I`
- Right-clicking on an image will bring up the context menu, which includes
  actions such as copying and pasting tags and moving or copying selected
  images to another directory.

### Image Tags pane

- Add a tag: Type the tag into the `Add Tag` box and press `Enter`
- ⭐ Add the first tag suggested by autocomplete: `Ctrl`+`Enter`
- Add a tag to multiple images: Select the images in the image list add
  the tag
- Delete a tag: Select the tag and press `Delete`
- Rename a tag: Double-click the tag, or select the tag and press `F2`
- Reorder tags: Drag and drop the tags
- Select multiple tags: Hold `Ctrl` or `Shift` and click the tags

### All Tags pane

- Show all images containing a tag: Select the tag (When `Tag click action` is
  set to `Filter images for tag`)
- Add a tag to selected images: Click the tag (When `Tag click action` is set
  to `Add tag to selected images`)
- Delete all instances of a tag: Select the tag and press `Delete`
- Rename all instances of a tag: Double-click the tag, or select the tag and
  press `F2`

The `Edit` menu contains additional features for batch tag operations, such as
`Find and Replace` (`Ctrl`+`R`) and `Batch Reorder Tags` (`Ctrl`+`B`).
