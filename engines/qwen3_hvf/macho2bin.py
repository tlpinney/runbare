#!/usr/bin/env python3
"""Extract flat raw ARM64 binary image from an Apple `ld -preload` Mach-O."""
import struct
import sys

MH_MAGIC_64 = 0xFEEDFACF
LC_SEGMENT_64 = 0x19

def extract_flat_binary(macho_path: str, out_path: str, base_addr: int = 0x40000000) -> int:
    with open(macho_path, "rb") as f:
        data = f.read()

    magic, _cputype, _cpusubtype, _filetype, ncmds, _sizeofcmds, _flags, _reserved = struct.unpack_from("<8I", data, 0)
    if magic != MH_MAGIC_64:
        raise ValueError(f"Unexpected Mach-O magic: 0x{magic:08x}")

    segments = []
    offset = 32
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<2I", data, offset)
        if cmd == LC_SEGMENT_64:
            segname, vmaddr, vmsize, fileoff, filesize, _maxprot, _initprot, _nsects, _segflags = struct.unpack_from(
                "<16s4Q4I", data, offset + 8
            )
            name = segname.split(b"\x00", 1)[0].decode("ascii", errors="replace")
            if filesize > 0 and vmaddr >= base_addr:
                segments.append((name, vmaddr, vmsize, fileoff, filesize))
        offset += cmdsize

    if not segments:
        raise ValueError("No loadable LC_SEGMENT_64 segments found")

    end_addr = max(vmaddr + filesize for _, vmaddr, _, _, filesize in segments)
    image = bytearray(end_addr - base_addr)
    for name, vmaddr, _vmsize, fileoff, filesize in segments:
        rel = vmaddr - base_addr
        image[rel : rel + filesize] = data[fileoff : fileoff + filesize]

    # Trim trailing zero padding added by segment page alignment for accurate binary size stats
    trimmed_len = len(image.rstrip(b"\x00"))
    # Align up to 16 bytes
    trimmed_len = max(16, (trimmed_len + 15) & ~15)
    with open(out_path, "wb") as f:
        f.write(image[:trimmed_len])
    return trimmed_len

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <input.macho> <output.bin>", file=sys.stderr)
        sys.exit(1)
    sz = extract_flat_binary(sys.argv[1], sys.argv[2])
    print(f"Extracted bare-metal ARM64 kernel: {sz} bytes -> {sys.argv[2]}")
