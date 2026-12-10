"""The single-track fragmented MP4 subset emitted by the continuous encoder."""
from __future__ import annotations

import struct
from dataclasses import dataclass

from common import MediaError


@dataclass(frozen=True)
class Box:
    kind: bytes
    start: int
    payload: int
    end: int


def boxes(data, start=0, end=None):
    end = len(data) if end is None else end
    while start < end:
        if end - start < 8:
            raise MediaError("MP4 box header truncated")
        length, kind = struct.unpack_from(">I4s", data, start)
        header = 8
        if length == 1 and end - start >= 16:
            length = struct.unpack_from(">Q", data, start + 8)[0]
            header = 16
        if length < header or start + length > end:
            raise MediaError(f"MP4 box truncated: {kind!r}")
        yield Box(kind, start, start + header, start + length)
        start += length


def child(data, parent, kind, skip=0):
    start, end = (0, len(data)) if parent is None else (parent.payload + skip, parent.end)
    matches = [box for box in boxes(data, start, end) if box.kind == kind]
    if len(matches) != 1:
        raise MediaError(f"Expected one MP4 {kind.decode()} box")
    return matches[0]


def read_header(stream):
    header = stream.read(8)
    if not header:
        return None
    if len(header) != 8:
        raise MediaError("MP4 box header truncated")
    size, kind = struct.unpack(">I4s", header)
    if size == 1:
        extra = stream.read(8)
        if len(extra) != 8:
            raise MediaError("MP4 extended box header truncated")
        header += extra
        size = int.from_bytes(extra, "big")
    if size < len(header):
        raise MediaError(f"MP4 {kind!r} box has no explicit length")
    return kind, header, size


def read_box(stream, limit=16 * 1024**2):
    box = read_header(stream)
    if box is None:
        return None
    kind, header, size = box
    if size > limit:
        raise MediaError(f"MP4 {kind!r} metadata box is too large")
    data = stream.read(size - len(header))
    if len(data) != size - len(header):
        raise MediaError(f"MP4 {kind!r} payload truncated")
    return kind, header + data


def u32(data, offset):
    return struct.unpack_from(">I", data, offset)[0]


@dataclass(frozen=True)
class Init:
    track: int
    timescale: int
    sample_description: bytes
    extradata: bytes
    defaults: tuple[int, int, int, int]

    @classmethod
    def parse(cls, data):
        child(data, None, b"ftyp")
        moov = child(data, None, b"moov")
        trak = child(data, moov, b"trak")
        if any(box.kind == b"edts" for box in boxes(data, trak.payload, trak.end)):
            raise MediaError("Unexpected edit list in preview initialization")
        tkhd = child(data, trak, b"tkhd")
        track = u32(data, tkhd.payload + (20 if data[tkhd.payload] else 12))
        mdia = child(data, trak, b"mdia")
        mdhd = child(data, mdia, b"mdhd")
        timescale = u32(data, mdhd.payload + (20 if data[mdhd.payload] else 12))
        stbl = child(data, child(data, mdia, b"minf"), b"stbl")
        stsd = child(data, stbl, b"stsd")
        avc1 = child(data, stsd, b"avc1", 8)
        avcc = child(data, avc1, b"avcC", 78)
        trex = child(data, child(data, moov, b"mvex"), b"trex")
        default_track, *defaults = struct.unpack_from(">5I", data, trex.payload + 4)
        if default_track != track or defaults[0] != 1:
            raise MediaError("Unexpected fragmented MP4 sample description")
        return cls(track, timescale, data[stsd.payload:stsd.end],
                   data[avcc.payload:avcc.end], tuple(defaults))

    def compatible(self, other):
        for key in ("track", "timescale", "extradata", "sample_description", "defaults"):
            if getattr(self, key) != getattr(other, key):
                raise MediaError(f"无法续写预览：fMP4 初始化信息 {key} 不兼容")


def rewrite(moof, mdat_header, mdat_size, read_sample, init, sequence, offset, expected_dts, step):
    """Rebase one complete fragment, returning the bytes and its sample count."""
    data = bytearray(moof)
    root = child(data, None, b"moof")
    mfhd = child(data, root, b"mfhd")
    traf = child(data, root, b"traf")
    tfhd = child(data, traf, b"tfhd")
    pos = tfhd.payload
    flags, track = struct.unpack_from(">2I", data, pos)
    if track != init.track or flags & ~0x02003A or not flags & 0x020000:
        raise MediaError("Unexpected fMP4 track or absolute fragment offsets")
    pos += 8
    desc, duration, size, sample_flags = init.defaults
    values = [desc, duration, size, sample_flags]
    for index, bit in enumerate((2, 8, 16, 32)):
        if flags & bit:
            values[index] = u32(data, pos)
            pos += 4
    desc, duration, size, sample_flags = values
    if desc != 1 or pos != tfhd.end:
        raise MediaError("Unexpected fMP4 sample description index")
    tfdt = child(data, traf, b"tfdt")
    if data[tfdt.payload] != 1 or tfdt.end - tfdt.payload != 12:
        raise MediaError("Encoder must emit a 64-bit tfdt")
    dts = struct.unpack_from(">Q", data, tfdt.payload + 4)[0] + offset
    if dts != expected_dts:
        raise MediaError(f"fMP4 DTS discontinuity: {dts} != {expected_dts}")
    trun = child(data, traf, b"trun")
    flags, count, data_offset = struct.unpack_from(">IIi", data, trun.payload)
    payload = len(mdat_header)
    if (not count or not flags & 1 or flags & ~0x01000F05
            or data_offset != len(moof) + payload):
        raise MediaError("Unexpected fMP4 sample run layout")
    pos = trun.payload + 12
    first_flags = sample_flags
    if flags & 4:
        first_flags = u32(data, pos)
        pos += 4
    consumed = payload
    for index in range(count):
        fields = [duration, size, first_flags if index == 0 else sample_flags, 0]
        for field, bit in enumerate((0x100, 0x200, 0x400, 0x800)):
            if flags & bit:
                if pos + 4 > trun.end:
                    raise MediaError("Truncated fMP4 sample run")
                fields[field] = u32(data, pos)
                pos += 4
        sample_duration, sample_size, sync, composition = fields
        if sample_duration != step or composition or not 0 < sample_size <= mdat_size - consumed:
            raise MediaError("Unexpected fMP4 sample duration, PTS/DTS or size")
        if index == 0:
            length_bytes = (init.extradata[4] & 3) + 1
            sample = read_sample(sample_size)
            if len(sample) != sample_size or sync & 0x10000 or not has_idr(sample, length_bytes):
                raise MediaError("fMP4 fragment does not start with an H.264 IDR")
        consumed += sample_size
    if consumed != mdat_size or pos != trun.end:
        raise MediaError("fMP4 sample sizes do not match mdat")
    struct.pack_into(">I", data, mfhd.payload + 4, sequence)
    struct.pack_into(">Q", data, tfdt.payload + 4, dts)
    return bytes(data), count


def has_idr(sample, width):
    pos = 0
    while pos + width < len(sample):
        size = int.from_bytes(sample[pos:pos + width], "big")
        pos += width
        if not size or pos + size > len(sample):
            return False
        if sample[pos] & 31 == 5:
            return True
        pos += size
    return False
