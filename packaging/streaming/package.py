"""Verify the exact unsigned input and the payload-preserving signed copy."""
from pathlib import Path
from io import BytesIO
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

SOURCE = "2406da577388f804606cafcb4ce44c1d4e3e95f61a6582ce50513c2dc65fe201"
HEAD = "249080c49312e88b908f128f8cf12f29d96a4ce6"
ARCHIVE = "2b627b8f36377f9994e47a18ad12d14f28cc8cd334de378ac10e154f15904501"
BUILD = "34e518990ace1e1ceb313ba91c56f8c6df7d049707124faab9cabeedc9ba5352"
INPUT = "8780ed3d355bcd74ac517c49d1544a9fb3cc743da80cbb44d4d491d4f5f62830"
NAME = "xllama_1.16.0.0_x64.msix"
RECEIPT = "BUILD-RECEIPT.json"
CATALOG = "AppxMetadata/CodeIntegrity.cat"
SIGNATURE = "AppxSignature.p7x"
TYPES = "[Content_Types].xml"
EXE = "2d9333613ca7ad1dba10d754a11929de9a9c7bd8d032228667be0fbe98cc9c38"


def check(ok):
    if not ok:
        raise ValueError("package invariant")


def digest(b):
    return hashlib.sha256(b).hexdigest()


def members(blob, count):
    with zipfile.ZipFile(BytesIO(blob)) as z:
        names = z.namelist()
        check(len(set(x.casefold() for x in names)) == len(names) == count)
        check(sum(i.file_size for i in z.infolist()) < 256 * 1024**2)
        for n in names:
            check(not re.search(r"[\\:]", n) and not set(n.split("/")) & {"", ".", ".."})
        return {n: z.read(n) for n in names}


def original(blob):
    check(len(blob) == 22628062 and digest(blob) == INPUT)
    data = members(blob, 80)
    check(SIGNATURE not in data and b"appxsignature" not in data[TYPES].lower())
    check(digest(data["xllama.exe"]) == EXE)
    root = ET.fromstring(data["AppxManifest.xml"])
    check(root.find("{*}Identity").attrib == dict(Name="GianlucaMazza.xllama",
          Publisher="CN=xllama-dev", Version="1.16.0.0", ProcessorArchitecture="x64"))
    check(root.find(".//{*}Application").attrib == dict(Id="xllama",
          Executable="xllama.exe", EntryPoint="xllama.App"))
    return data


def prepare(archive, target):
    check(archive.stat().st_size == 22464245)
    blob = archive.read_bytes()
    check(digest(blob) == ARCHIVE)
    files = members(blob, 3)
    check(set(files) == {NAME, RECEIPT, "reader-tests.xml"} and digest(files[RECEIPT]) == BUILD)
    row = json.loads(files[RECEIPT])
    check(row["signed"] is False and row["deploy"] is False and row["model_runs"] == 0)
    check((row["run"], row["attempt"], row["job"], row["head"], row["source_sha256"]) ==
          ("52385020241", "1", "compile", HEAD, SOURCE))
    check(row["package"] == {"name": NAME, "sha256": INPUT, "bytes": 22628062})
    check(row["tree"] == "48c8126e50e4dc37c842f3f158949623fb881b96")
    check(row["llama"] == "8642541b255bfb5dc39cd351a178be09013a55d6")
    check(row["patched_llama_tree"] == "822f2d5e35a9a7f1fb96d2930a438952b5eabcd9")
    check(row["msbuild"]["XllamaMoeStreaming"] == "true")
    check(row["schema"] == "streaming-reader-unsigned-v2")
    check(row["patch_sha256"] == "24a3f3228290412996e1c7e31247e17b5e81f17822c562a3ed9b87cacbdce758")
    check(row["msbuild"]["AppxPackageSigningEnabled"] == row["msbuild"]["SignAssembly"] == "false")
    junit = files["reader-tests.xml"]
    check(digest(junit) == "fafcddbefcebc1e3539240c63564bc929f45ee501918661b1f09f5e7e27b78c2")
    check(row["reader_tests"] == {"passed": ["held-reader", "staged-reader", "stream-owner"], "doctest_sha256": "44faa038e9c3f9728efbda143748d01124ea0a27f4bf78f35a15d8fab2e039fb", "sha256": digest(junit)})
    cases = ET.fromstring(junit).findall("testcase")
    check(sorted(case.get("name") for case in cases) == row["reader_tests"]["passed"])
    check(all(c.get("status") == "run" and all(c.find(x) is None for x in ("failure", "error", "skipped")) for c in cases))
    original(files[NAME])
    with target.open("xb") as f:
        f.write(files[NAME])


def types(raw):
    nodes = ET.fromstring(raw)
    check(nodes.tag == "{http://schemas.openxmlformats.org/package/2006/content-types}Types")
    return sorted((e.tag, tuple(sorted(e.attrib.items()))) for e in nodes)


def compare(a, b):
    check(set(b) == set(a) | {SIGNATURE, CATALOG})
    check(b[SIGNATURE].startswith(b"PKCX") and len(b[SIGNATURE]) > 512)
    check(b[CATALOG].startswith(b"0") and len(b[CATALOG]) > 512)
    check(all(a[k] == b[k] for k in a if k != TYPES))
    entries = types(b[TYPES])
    tag = "{http://schemas.openxmlformats.org/package/2006/content-types}Override"
    for part, mime in [(SIGNATURE, "application/vnd.ms-appx.signature"),
                       (CATALOG, "application/vnd.ms-pkiseccat")]:
        entries.remove((tag, (("ContentType", mime), ("PartName", "/" + part))))
    check(entries == types(a[TYPES]))


MANIFEST = "AppxManifest.xml"
BLOCKS = "AppxBlockMap.xml"


def payload(source):
    files = original(source.read_bytes())
    del files[BLOCKS], files[TYPES]
    old = b'<Identity Name="GianlucaMazza.xllama" Publisher="CN=xllama-dev" Version="1.16.0.0" ProcessorArchitecture="x64" />'
    check(files[MANIFEST].count(old) == 1)
    files[MANIFEST] = files[MANIFEST].replace(old, old.replace(b"1.16.0.0", b"1.16.0.1"))
    check(ET.fromstring(files[MANIFEST]).find("{*}Identity").get("Version") == "1.16.0.1")
    return files


def stage(source, directory):
    files = payload(source)
    directory.mkdir()
    for n, data in files.items():
        target = directory / n
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as out:
            out.write(data)


def repacked(source, path):
    import base64
    import struct
    check(0 < path.stat().st_size < 256 * 1024**2)
    blob = path.read_bytes()
    data = members(blob, 80)
    files = payload(source)
    check(set(data) == set(files) | {TYPES, BLOCKS})
    check(all(data[k] == v for k, v in files.items()))
    check(types(data[TYPES]) == types(original(source.read_bytes())[TYPES]))
    root = ET.fromstring(data[BLOCKS])
    check(root.tag == "{http://schemas.microsoft.com/appx/2010/blockmap}BlockMap")
    check(root.get("HashMethod") == "http://www.w3.org/2001/04/xmlenc#sha256")
    seen = set()
    with zipfile.ZipFile(BytesIO(blob)) as z:
        for item in root.findall("{*}File"):
            n = item.attrib["Name"].replace("\\", "/")
            check(n in files and n not in seen)
            seen.add(n)
            off = z.getinfo(n).header_offset
            check(int(item.attrib["LfhSize"]) == 30 + sum(struct.unpack_from("<HH", blob, off + 26)))
            value = files[n]
            check(int(item.attrib["Size"]) == len(value))
            check([base64.b64decode(x.attrib["Hash"], validate=True).hex() for x in item.findall("{*}Block")] ==
                  [digest(value[i:i+65536]) for i in range(0, len(value), 65536)])
            for x in item.findall("{*}FileHash"):
                check(base64.b64decode(x.attrib["Hash"], validate=True).hex() == digest(value))
    check(seen == set(files))
    return data


def verify(source, packed, signed):
    check(packed.stat().st_size < signed.stat().st_size < packed.stat().st_size + 131072)
    compare(repacked(source, packed), members(signed.read_bytes(), 82))


if __name__ == "__main__":
    try:
        mode, *paths = sys.argv[1:]
        {"prepare": prepare, "stage": stage, "packed": repacked, "verify": verify}[mode](*map(Path, paths))
    except Exception:
        sys.exit("Package check refused")
    print("Package check passed", mode)
