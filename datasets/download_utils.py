"""
datasets/download_utils.py

Purpose
-------
Single reusable "download + verify + extract" routine shared by every
dataset-specific download script. Handles the failure modes that actually
bite on multi-GB dataset downloads (review item #11): resuming an
interrupted download instead of restarting from zero, skipping the network
entirely if the dataset is already extracted, and verifying a checksum when
the caller has one to check against.

Dependencies
------------
- urllib.request, tarfile, zipfile, hashlib, pathlib

Public API
----------
- download_file()      : url, dest Path -> Path, streams to disk, resumes partial downloads
- verify_checksum()     : Path, expected sha256 -> bool
- extract_archive()     : archive Path, dest_dir Path -> None, handles .tar.gz/.zip
- download_and_extract(): url, dest_dir Path, sha256, dry_run -> Path, full convenience wrapper
"""

from __future__ import annotations

import hashlib
import re
import tarfile
import urllib.request
import zipfile
from pathlib import Path

_EXTRACTED_MARKER = ".extracted"
_ILLEGAL_PATH_CHARS = re.compile(r'[<>:"|?*\x00-\x1f]')
_MAX_FILENAME_LEN = 100  # keeps full paths safely under Windows' classic 260-char MAX_PATH


def _truncate_long_filename(name: str) -> str:
    """Shorten an over-long filename, preserving its extension and adding a
    short content hash so truncated names stay unique.

    Example:
        >>> _truncate_long_filename("short.mid")
        'short.mid'
        >>> long_name = "a" * 150 + ".mid"
        >>> truncated = _truncate_long_filename(long_name)
        >>> len(truncated) <= 100 and truncated.endswith(".mid")
        True
    """
    if len(name) <= _MAX_FILENAME_LEN:
        return name

    digest = hashlib.md5(name.encode("utf-8")).hexdigest()[:8]  # noqa: S324 — uniqueness aid, not security
    stem, dot, ext = name.rpartition(".")
    if dot and len(ext) <= 6:
        budget = _MAX_FILENAME_LEN - len(ext) - len(digest) - 2  # for the '.' and '_'
        return f"{stem[:budget]}_{digest}.{ext}"
    budget = _MAX_FILENAME_LEN - len(digest) - 1
    return f"{name[:budget]}_{digest}"


def _sanitize_member_path(raw_name: str) -> str | None:
    """Strip characters that are illegal in Windows paths (and control
    characters everywhere) from an archive member's path, and drop any
    '..'/empty segments to prevent path traversal. Applied uniformly on
    every platform so extraction behaves the same regardless of which OS
    originally created the archive vs which OS is extracting it — this is
    what crashed on Windows when a Lakh MIDI filename contained '?'.

    Example:
        >>> _sanitize_member_path("clean_midi/Artist/Song ?.mid")
        'clean_midi/Artist/Song _.mid'
        >>> _sanitize_member_path("../../etc/passwd")
        'etc/passwd'
    """
    parts = []
    for part in raw_name.replace("\\", "/").split("/"):
        if part in ("", ".", ".."):
            continue
        cleaned = _ILLEGAL_PATH_CHARS.sub("_", part).rstrip(" .")
        cleaned = _truncate_long_filename(cleaned)
        if cleaned:
            parts.append(cleaned)
    return "/".join(parts) or None


def verify_checksum(path: Path, expected_sha256: str) -> bool:
    """Compare a file's SHA-256 digest against an expected value.

    Example:
        >>> import hashlib, tempfile
        >>> p = Path(tempfile.mktemp())
        >>> _ = p.write_bytes(b"hello")
        >>> verify_checksum(p, hashlib.sha256(b"hello").hexdigest())
        True
    """
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected_sha256


def download_file(url: str, dest: Path, chunk_size: int = 1 << 20) -> Path:
    """Stream a URL to disk in chunks, resuming from an existing partial file
    via an HTTP Range request if one is present (review item #11).

    Example:
        >>> download_file("https://example.com/f.zip", Path("/tmp/f.zip"))  # doctest: +SKIP
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    resume_from = dest.stat().st_size if dest.exists() else 0

    request = urllib.request.Request(url)
    if resume_from:
        request.add_header("Range", f"bytes={resume_from}-")
        print(f"  resuming {dest.name} from byte {resume_from}")

    mode = "ab" if resume_from else "wb"
    with urllib.request.urlopen(request) as response, dest.open(mode) as out_file:
        is_partial = response.status == 206
        total = int(response.headers.get("Content-Length", 0)) + (resume_from if is_partial else 0)
        written = resume_from if is_partial else 0
        if resume_from and not is_partial:
            # server ignored the Range header — file must be re-downloaded from scratch
            out_file.seek(0)
            out_file.truncate()
            written = 0

        while chunk := response.read(chunk_size):
            out_file.write(chunk)
            written += len(chunk)
            if total:
                print(f"\r  {dest.name}: {written / total:.0%}", end="", flush=True)
    print()
    return dest


def extract_archive(archive_path: Path, dest_dir: Path) -> None:
    """Extract a .tar.gz or .zip archive into dest_dir, sanitizing every
    member path first (review-driven fix: some real-world archives, e.g.
    Lakh Clean MIDI, contain filenames with characters like '?' that are
    illegal on Windows and crash a naive extractall()).

    Example:
        >>> extract_archive(Path("/tmp/f.zip"), Path("/tmp/out"))  # doctest: +SKIP
    """
    dest_dir.mkdir(parents=True, exist_ok=True)

    if archive_path.suffixes[-2:] == [".tar", ".gz"] or archive_path.suffix == ".tgz":
        with tarfile.open(archive_path, "r:gz") as tar:
            for member in tar.getmembers():
                safe_name = _sanitize_member_path(member.name)
                if safe_name is None:
                    continue
                member.name = safe_name
                tar.extract(member, dest_dir)  # noqa: S202 — member.name already sanitized above

    elif archive_path.suffix == ".zip":
        with zipfile.ZipFile(archive_path) as zf:
            for info in zf.infolist():
                safe_name = _sanitize_member_path(info.filename)
                if safe_name is None:
                    continue
                target = dest_dir / safe_name
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, target.open("wb") as dst:
                    dst.write(src.read())
    else:
        raise ValueError(f"Unsupported archive type: {archive_path.suffix}")


def download_and_extract(url: str, dest_dir: Path, sha256: str | None = None,
                          dry_run: bool = False, force: bool = False) -> Path:
    """Download a URL into dest_dir and extract it if it's an archive.

    Skips the network entirely if `dest_dir/.extracted` already exists,
    unless `force=True` (review item #11: "detect already-downloaded
    datasets"). `dry_run=True` only resolves paths and creates directories —
    used by CI and self-tests that can't reach external hosts.

    Example:
        >>> download_and_extract("https://example.com/f.zip", Path("/tmp/out"), dry_run=True)
        PosixPath('/tmp/out/f.zip')
    """
    archive_path = dest_dir / Path(url).name
    marker = dest_dir / _EXTRACTED_MARKER

    if dry_run:
        dest_dir.mkdir(parents=True, exist_ok=True)
        return archive_path

    if marker.exists() and not force:
        print(f"  {dest_dir} already extracted (found {marker.name}) — skipping download. Use force=True to redo.")
        return archive_path

    download_file(url, archive_path)

    if sha256 is not None:
        if not verify_checksum(archive_path, sha256):
            raise ValueError(f"Checksum mismatch for {archive_path.name}: expected {sha256}")
        print(f"  checksum OK for {archive_path.name}")

    if archive_path.suffix in (".gz", ".zip", ".tgz"):
        extract_archive(archive_path, dest_dir)
    marker.write_text("ok")
    return archive_path


if __name__ == "__main__":
    import shutil
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        result = download_and_extract("https://example.com/sample_dataset.tar.gz", Path(tmp) / "raw", dry_run=True)
        assert result.name == "sample_dataset.tar.gz"
        assert (Path(tmp) / "raw").exists()

        # skip-if-already-extracted: touch the marker, confirm force=False short-circuits
        already_dir = Path(tmp) / "already"
        already_dir.mkdir()
        (already_dir / ".extracted").write_text("ok")
        skipped = download_and_extract("https://example.com/should_not_fetch.zip", already_dir)
        assert skipped.name == "should_not_fetch.zip"  # path resolved, but no network call was made

        # checksum verification
        sample = Path(tmp) / "sample.txt"
        sample.write_bytes(b"hello world")
        good_hash = hashlib.sha256(b"hello world").hexdigest()
        assert verify_checksum(sample, good_hash) is True
        assert verify_checksum(sample, "0" * 64) is False

        # Windows-illegal filename in a real archive (the actual bug this fixes):
        # Lakh Clean MIDI contains files like "Vous permettez Monsieur ?.mid", which
        # crashes a naive tar.extractall() with OSError on Windows.
        assert _sanitize_member_path("Artist/Song ?.mid") == "Artist/Song _.mid"
        # '..' segments are stripped (not preserved as an escape attempt), so the
        # result always stays confined under dest_dir regardless of archive contents.
        assert _sanitize_member_path("../../etc/passwd") == "etc/passwd"

        # Real-world case: some Lakh MIDI filenames are 180+ characters (a whole
        # tracklist crammed into one name), which blows past Windows' classic
        # 260-char MAX_PATH even after illegal-character sanitization alone.
        long_name = ("Party Mix 4_ Weil dein Herz dich verraet Du bist alles auf dieser Welt "
                     "Wenn du einsam bist Sandy Goodbye Liebe kann so viel verzeihen.mid")
        assert len(long_name) > 100
        sanitized_long = _sanitize_member_path(f"clean_midi/Brunner & Brunner/{long_name}")
        final_segment = sanitized_long.split("/")[-1]
        assert len(final_segment) <= 100, f"expected truncated filename, got {len(final_segment)} chars"
        assert final_segment.endswith(".mid")

        tricky_tar = Path(tmp) / "tricky.tar.gz"
        with tarfile.open(tricky_tar, "w:gz") as tar:
            import io
            data = b"MThd fake midi bytes"
            info = tarfile.TarInfo(name="clean_midi/Artist/Song ?.mid")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

        extract_dir = Path(tmp) / "extracted"
        extract_archive(tricky_tar, extract_dir)
        extracted_file = extract_dir / "clean_midi" / "Artist" / "Song _.mid"
        assert extracted_file.exists(), f"expected sanitized path, found: {list(extract_dir.rglob('*'))}"

        shutil.rmtree(tmp, ignore_errors=True)

    print("download_utils.py OK — dry-run resolution, skip-if-extracted, checksum verification, "
          "and Windows-illegal-filename sanitization all pass")
