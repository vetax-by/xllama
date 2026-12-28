"""Verify the exact unsigned input and the payload-preserving signed copy."""
from pathlib import Path
from io import BytesIO
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

SOURCE = "41ea8231fce7f48dfb6de7a5a1108d54c40f1b5ee0d8c9524bba121a0e5a3fe2"
HEAD = "a9baea82f990737d2d856020482626c3bd88ae54"
ARCHIVE = "b7e91e2ee0e5a45cdc0071ae3b800ac081cfc2b3c0c2c3bb6c7bc8ad85edc505"
BUILD = "8df2bd0ee457c2330f3bc0401b6eefa7a6f1fd3d72e94d6737479faa652e9e40"
INPUT = "1ad7ee511d2c14a75bb8d75313fea35e97f95de20ca828d70def993445b50c3a"
NAME = "xllama_1.16.0.0_x64.msix"
RECEIPT = "BUILD-RECEIPT.json"
CATALOG = "AppxMetadata/CodeIntegrity.cat"
SIGNATURE = "AppxSignature.p7x"
TYPES = "[Content_Types].xml"
EXE = "514564bb1273f93d0d3a9a691788fc974fcd6b7a463c7fc91599176fa2b7abf5"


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
    check(len(blob) == 22592814 and digest(blob) == INPUT)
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
    check(archive.stat().st_size == 22426054)
    blob = archive.read_bytes()
    check(digest(blob) == ARCHIVE)
    files = members(blob, 2)
    check(set(files) == {NAME, RECEIPT} and digest(files[RECEIPT]) == BUILD)
    row = json.loads(files[RECEIPT])
    check(row["signed"] is False and row["deploy"] is False and row["model_runs"] == 0)
    check((row["run"], row["attempt"], row["job"], row["head"], row["source_sha256"]) ==
          ("52265499175", "1", "compile", HEAD, SOURCE))
    check(row["package"] == {"name": NAME, "sha256": INPUT, "bytes": 22592814})
    check(row["tree"] == "508ffa83020bff1775ccebf30149c98e602a94dd")
    check(row["llama"] == "8642541b255bfb5dc39cd351a178be09013a55d6")
    check(row["patched_llama_tree"] == "822f2d5e35a9a7f1fb96d2930a438952b5eabcd9")
    check(row["msbuild"]["XllamaMoeStreaming"] == "true")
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
    check(source.stat().st_size == 22592814 and 22592814 < signed.stat().st_size < 22723886)
    compare(original(source.read_bytes()), members(signed.read_bytes(), 82))


if __name__ == "__main__":
    try:
        mode, one, two = sys.argv[1:]
        {"prepare": prepare, "verify": verify}[mode](Path(one), Path(two))
    except Exception:
        sys.exit("Package check refused")
    print("Package check passed", mode)
