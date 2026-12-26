import hashlib
import json
from pathlib import Path


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seal(value):
    return {**value, "fingerprint": fingerprint(value)}


def verify_seal(value):
    fields = dict(value)
    digest = fields.pop("fingerprint", None)
    if fingerprint(fields) != digest:
        raise ValueError("Artifact fingerprint mismatch")


def validate_checkpoint(path, context):
    path = Path(path)
    digest = file_sha256(path)
    record = json.loads(Path(str(path) + ".json").read_text())
    verify_seal(record)
    if record != seal({**context, "checkpoint_sha256": digest}):
        raise ValueError(f"Checkpoint provenance does not match this fold or configuration: {path}")
    return record


def verified_checkpoint_bytes(path, context):
    provenance = validate_checkpoint(path, context)
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != provenance["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed while loading")
    return content, provenance


def read(path):
    doc = json.loads(path.read_text())
    verify_seal(doc)
    return doc
