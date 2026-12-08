#!/usr/bin/env python3
import argparse
import hashlib
import html
import json
import shutil
import tomllib
import zipfile
from pathlib import Path

PAGE = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>{name} for Blender</title></head>
<body>
<h1>{name} for Blender</h1>
<p>In Blender {blender} or later, open Edit &gt; Preferences &gt; Get Extensions, choose Repositories &gt; Add Remote Repository and enter:</p>
<pre>{url}</pre>
<p>Or download <a href="{archive}">{archive}</a> ({version}) and drag it into Blender.</p>
</body>
</html>
"""


def manifest_of(archive: Path) -> dict:
    with zipfile.ZipFile(archive) as package:
        return tomllib.loads(package.read("blender_manifest.toml").decode())


def entry_of(archive: Path) -> dict:
    entry = {key: value for key, value in manifest_of(archive).items() if key != "build"}
    entry["archive_url"] = f"./{archive.name}"
    entry["archive_size"] = archive.stat().st_size
    entry["archive_hash"] = "sha256:" + hashlib.sha256(archive.read_bytes()).hexdigest()
    return entry


def main():
    parser = argparse.ArgumentParser(description="Writes a static Blender extension repository of extension zips")
    parser.add_argument("output", type=Path, help="the folder of the repository")
    parser.add_argument("url", help="the URL of index.json once the folder is served")
    parser.add_argument("archives", type=Path, nargs="+", help="the extension zips")
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    entries = []
    for archive in options.archives:
        shutil.copyfile(archive, options.output / archive.name)
        entries.append(entry_of(options.output / archive.name))
    index = {"version": "v1", "blocklist": [], "data": entries}
    (options.output / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    first = entries[0]
    page = PAGE.format(name=html.escape(first["name"]), blender=html.escape(first["blender_version_min"]), url=html.escape(options.url),
                       archive=html.escape(options.archives[0].name), version=html.escape(first["version"]))
    (options.output / "index.html").write_text(page)


main()
