"""Verify the progan_train 7z multi-volume structure without downloading it.

Builds sparse placeholder volumes of the exact upstream sizes that contain only the
real 32-byte signature header and the real end header (fetched by HTTP range), then
asks `7z l -slt` to list the archive. Output: data/meta/progan_train_7z_listing.txt
"""
import json, os, struct, subprocess, sys, urllib.request, zlib, pathlib

REV = "f287cf3c3e92ca2e5451ce200bab8b6f5e0175b2"
BASE = f"https://huggingface.co/datasets/sywang/CNNDetection/resolve/{REV}/"
ROOT = pathlib.Path(__file__).resolve().parents[1]
META = ROOT / "data" / "meta"
SIZES = [10737418240] * 6 + [10499493436]
NAMES = [f"progan_train.7z.{i:03d}" for i in range(1, 8)]

def fetch(name, start, end):
    req = urllib.request.Request(BASE + name, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()

def main():
    sig = fetch(NAMES[0], 0, 31)
    assert sig[:6] == b"7z\xbc\xaf\x27\x1c", sig[:6]
    start_crc, = struct.unpack("<I", sig[8:12])
    assert zlib.crc32(sig[12:32]) == start_crc, "start header CRC mismatch"
    nho, nhs, nhcrc = struct.unpack("<QQI", sig[12:32])
    total = sum(SIZES)
    hdr_abs = 32 + nho
    assert hdr_abs + nhs == total, (hdr_abs, nhs, total)
    # locate header in the last volume
    off_last = total - SIZES[-1]
    hdr = fetch(NAMES[-1], hdr_abs - off_last, hdr_abs - off_last + nhs - 1)
    assert zlib.crc32(hdr) == nhcrc, "next header CRC mismatch"
    work = ROOT / "data" / "tmp_7z_sparse"
    work.mkdir(parents=True, exist_ok=True)
    for i, (n, s) in enumerate(zip(NAMES, SIZES)):
        with open(work / n, "wb") as f:
            f.truncate(s)
            if i == 0:
                f.seek(0); f.write(sig)
            if i == len(NAMES) - 1:
                f.seek(hdr_abs - off_last); f.write(hdr)
    out = subprocess.run(["7z", "l", "-slt", str(work / NAMES[0])], capture_output=True, text=True)
    (META / "progan_train_7z_listing.txt").write_text(out.stdout + out.stderr)
    for n in NAMES:
        os.remove(work / n)
    work.rmdir()
    info = dict(next_header_offset=nho, next_header_size=nhs, total_bytes=total,
                inner_zip_offset=32, packed_stream_bytes=nho, start_header_crc_ok=True,
                next_header_crc_ok=True)
    (META / "progan_train_7z_structure.json").write_text(json.dumps(info, indent=2))
    print(out.stdout[-1500:])
    print(info)

if __name__ == "__main__":
    main()
