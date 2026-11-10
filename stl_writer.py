"""Fast binary STL writer using NumPy only (no Fusion imports)."""
import numpy as np


def write_binary_stl(path, verts, faces, header=b"TPMSDesigner"):
    tri = verts[faces].astype(np.float32)                    # (N, 3, 3)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, length, out=np.zeros_like(n), where=length > 0)

    record = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    data = np.zeros(len(faces), dtype=record)
    data["normal"] = n
    data["v"] = tri
    with open(path, "wb") as fh:
        fh.write(header.ljust(80, b" ")[:80])
        fh.write(np.uint32(len(faces)).tobytes())
        fh.write(data.tobytes())
    return len(faces)
