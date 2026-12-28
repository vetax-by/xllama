"""Verify the exact unsigned input and the payload-preserving signed copy."""
from pathlib import Path
from io import BytesIO
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

SOURCE = "901a0adf2c264d484908493ee3154caeeeaf0cbb09368e7142fc8e53ccce4276"
HEAD = "5caee3753d511e3f69e4a4c757da939454b428c2"
ARCHIVE = "4a566da26b24dd1ce926a59a4810fafc69cc85f4cb1a84ad7140165eb3786eed"
BUILD = "29314e910c71ff27d35f0887063dfeaf25443fab6307602de0abd13a8d28113c"
INPUT = "4d432819dcb07b128c09baa76288711c405ca28da8d6d3d4625712e9d15b4646"
NAME = "xllama_1.16.0.0_x64.msix"
RECEIPT = "BUILD-RECEIPT.json"
CATALOG = "AppxMetadata/CodeIntegrity.cat"
SIGNATURE = "AppxSignature.p7x"
TYPES = "[Content_Types].xml"
EXE = "430674c5399ca163195f306282884a3f9d74d9adcd023224f9c457bd169653c0"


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
    check(len(blob) == 22611319 and digest(blob) == INPUT)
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
    check(archive.stat().st_size == 22461039)
    blob = archive.read_bytes()
    check(digest(blob) == ARCHIVE)
    files = members(blob, 3)
    check(set(files) == {NAME, RECEIPT, "reader-tests.xml"} and digest(files[RECEIPT]) == BUILD)
    row = json.loads(files[RECEIPT])
    check(row["signed"] is False and row["deploy"] is False and row["model_runs"] == 0)
    check((row["run"], row["attempt"], row["job"], row["head"], row["source_sha256"]) ==
          ("52348177806", "1", "compile", HEAD, SOURCE))
    check(row["package"] == {"name": NAME, "sha256": INPUT, "bytes": 22611319})
    check(row["tree"] == "a0438e1ed2698c77c45577401a926a02d7a6a12f")
    check(row["llama"] == "8642541b255bfb5dc39cd351a178be09013a55d6")
    check(row["patched_llama_tree"] == "822f2d5e35a9a7f1fb96d2930a438952b5eabcd9")
    check(row["msbuild"]["XllamaMoeStreaming"] == "true")
    check(row["schema"] == "streaming-reader-unsigned-v1")
    check(row["patch_sha256"] == "700aad4e693aa029fe6418414b7a7131a50ccfc835926537e67db63baaae4b76")
    check(row["msbuild"]["AppxPackageSigningEnabled"] == row["msbuild"]["SignAssembly"] == "false")
    junit = files["reader-tests.xml"]
    check(digest(junit) == "346fa76f8b2463a17bf35810ce95fe74466fc03bab84489db2cb023f56bafbd9")
    check(row["reader_tests"] == {"passed": ["held-reader", "staged-reader"], "sha256": digest(junit)})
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


def verify(source, signed):
    check(source.stat().st_size == 22611319 and 22611319 < signed.stat().st_size < 22742391)
    compare(original(source.read_bytes()), members(signed.read_bytes(), 82))


if __name__ == "__main__":
    try:
        mode, one, two = sys.argv[1:]
        {"prepare": prepare, "verify": verify}[mode](Path(one), Path(two))
    except Exception:
        sys.exit("Package check refused")
    print("Package check passed", mode)
