"""Capture local CLI sessions on a POSIX PTY and render readable README animations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/assets/terminal"
NAMES = ("safety", "distributed", "recovery", "adaptive-lr", "agent", "replay")
COLS = 88
PROMPT = "$ "


def record(name: str) -> str:
    import fcntl
    import pty
    import termios

    # A disposable home, known shell and explicit interpreter keep user profiles,
    # shell history, credentials and machine-specific prompts out of the recording.
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "python").symlink_to(sys.executable)
        env = dict(
            HOME=tmp,
            PATH=tmp + os.pathsep + os.defpath,
            PS1=PROMPT,
            TERM="dumb",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONNOUSERSITE="1",
            LC_ALL="C",
        )
        pid, fd = pty.fork()
        if pid == 0:
            try:
                os.chdir(ROOT / "src")
                fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack("HHHH", 24, COLS, 0, 0))
                os.execve("/bin/sh", ["sh", "-i"], env)
            finally:
                os._exit(127)
        start = time.monotonic()
        events = []
        output = ""

        def read_until(suffix: str) -> None:
            nonlocal output
            while not output.endswith(suffix):
                if not select.select([fd], [], [], 15)[0] or time.monotonic() - start > 30:
                    raise TimeoutError(name)
                data = os.read(fd, 8192).decode("ascii")
                if not data:
                    raise RuntimeError("Unexpected EOF")
                events.append([round(time.monotonic() - start, 4), "o", data])
                output += data

        command = f"python -m wetrain demo {name}"
        try:
            read_until(PROMPT)
            for char in command:
                time.sleep(0.055)
                os.write(fd, char.encode())
                read_until(char)
            os.write(fd, b"\n")
            read_until("\r\n" + PROMPT)
            if not output.startswith(PROMPT + command + "\r\n") or "\x1b" in output or tmp in output:
                raise ValueError("Unexpected terminal transcript")
            os.write(fd, b"\x04")
            _, status = os.waitpid(pid, 0)

        except BaseException:
            try:
                os.kill(pid, 9)
                os.waitpid(pid, 0)
            except (ChildProcessError, ProcessLookupError):
                pass
            raise
        finally:
            os.close(fd)
        if status != 0:
            raise RuntimeError(f"Demo failed: {name}")
    header = dict(version=2, width=COLS, height=24, title=f"WeTrain / {name}")
    return "".join(json.dumps(row) + "\n" for row in [header, *events])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["capture", "render", "both"], default="both")
    parser.add_argument("--font", type=Path, help="Monospace TTF or TTC for rendering")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        path = OUT / f"{name}.cast"
        if args.mode != "render":
            path.write_text(record(name), encoding="ascii")
        if args.mode != "capture":
            render(name, path, args.font)
        print(name, flush=True)


def _color(line: str) -> str:
    if line.startswith(("Strategy ", "Policy ", "Schedule ", "Step   ")):
        return "#8fc5ff"
    if (
        line.startswith(("No protection", "independent", "Trust latest", "fixed ", "Checksum failures", "Step 8:"))
        or "hold:" in line
    ):
        return "#ffb187"
    if (
        line.startswith(
            ("WeTrain veto", "shared ", "Verify and resume", "adaptive ", "First ", "Out-of-range", "Updates after")
        )
        or "approve" in line
        or line.endswith("apply       skip")
    ):
        return "#5fe2bb"
    if line.startswith(("Synthetic ", "Replay compares")):
        return "#a6b7ce"
    return "#e1eaf7"


def render(name: str, path: Path, font_file: Path | None) -> None:
    from PIL import Image, ImageDraw, ImageFont

    font_file = font_file or Path("/System/Library/Fonts/Menlo.ttc")
    if not font_file.exists() and shutil.which("fc-match"):
        font_file = Path(subprocess.check_output(["fc-match", "-f", "%{file}", "monospace"], text=True))
    font = ImageFont.truetype(str(font_file), 21)
    small = ImageFont.truetype(str(font_file), 18)
    if font.getlength("i") != font.getlength("W"):
        raise ValueError("Use --font with a monospace font")
    events = [json.loads(s) for s in path.read_text(encoding="ascii").splitlines()[1:]]
    raw = "".join(data for _, _, data in events)
    command, *body, prompt = raw.split("\r\n")
    if prompt != PROMPT or command != f"{PROMPT}python -m wetrain demo {name}":
        raise ValueError("Unexpected command or prompt")
    rows = []
    for line in body:
        # Keep the two rejection reasons together on a continuation line.
        if len(line) > COLS and "hold: " in line:
            prefix, reasons = line.split("hold: ", 1)
            rows.extend([(prefix + "hold:", _color(line)), ("    " + reasons, _color(line))])
        else:
            rows.extend((line[i : i + COLS], _color(line)) for i in range(0, max(1, len(line)), COLS))
    columns = max(78, max(len(text) for text, _ in rows))
    pad = 30
    width = 2 * pad + round(font.getlength("M" * columns))
    spacing = 31
    height = 145 + spacing * (len(rows) + 1)
    screen = Image.new("RGB", (width, height), "#101b2b")
    draw = ImageDraw.Draw(screen)
    draw.rectangle((0, 0, width, 54), fill="#1b2b41")
    for i, color in enumerate(("#ff877f", "#f3c76d", "#61d6ad")):
        draw.ellipse((26 + i * 24, 21, 38 + i * 24, 33), fill=color)
    draw.text((110, 16), f"WeTrain  /  {name}", font=small, fill="#e1eaf7")
    draw.text(
        (width - pad, 16),
        f"CPU    {NAMES.index(name) + 1:02d} / {len(NAMES):02d}",
        anchor="ra",
        font=small,
        fill="#9ab5d5",
    )
    frames = []
    delays = []

    def frame(x: int, y: int, ms: int) -> None:
        snap = screen.copy()
        ImageDraw.Draw(snap).rectangle((x, y + 4, x + 10, y + 24), fill="#5fe2bb")
        frames.append(snap)
        delays.append(ms)

    # Echoed keystrokes come from the shell. Slow the reading pace for short runs.
    top = 78
    typed = ""
    for _, _, chunk in events:
        typed += chunk.split("\r")[0]
        draw.rectangle((pad, top, width - pad, top + spacing), fill="#101b2b")
        draw.text((pad, top), typed, font=font, fill="#72ebca")
        done = typed == command
        frame(pad + round(font.getlength(typed)), top, 480 if done else 70)
        if done:
            break
    y = top + spacing + 8
    for line, color in rows:
        draw.text((pad, y), line, font=font, fill=color)
        y += spacing
        frame(pad, y, 150 if line else 70)
    draw.text((pad, y), prompt, font=font, fill="#72ebca")
    frame(pad + round(font.getlength(prompt)), y, 6200)
    # A single palette keeps unchanged terminal cells stable across animation frames.
    palette = frames[-1].quantize(colors=128)
    indexed = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    # Show the complete result in clients that display only the first frame.
    indexed.insert(0, indexed[-1])
    delays.insert(0, 1200)
    indexed[0].save(
        path.with_suffix(".gif"),
        save_all=True,
        append_images=indexed[1:],
        comment=hashlib.sha256(path.read_bytes()).hexdigest().encode("ascii"),
        loop=0,
        duration=delays,
        disposal=1,
        optimize=True,
    )


if __name__ == "__main__":
    main()
