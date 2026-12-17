#!/usr/bin/env python3
"""Test hình học biểu cảm mới, không cần mở Qt."""
from face.screen_face import build, EXPRESSIONS, ORDER, KEYS, flatten

print("Expressions count:", len(EXPRESSIONS))
print("ORDER count:", len(ORDER))
print("KEYS length:", len(KEYS))

assert len(ORDER) == len(KEYS), "ORDER and KEYS must align"

for name in EXPRESSIONS:
    shapes = build(name, t=1.2, k=1.0, speaking=False)
    assert isinstance(shapes, list) and shapes, f"{name} produced no shapes"
    total_points = sum(len(flatten(s["ops"])) for s in shapes)
    print(f"  {name:12s}: {len(shapes):2d} shapes, {total_points:4d} points")

for new_name in ("quan_tam", "tinh_nghich"):
    assert new_name in EXPRESSIONS, f"{new_name} missing"
    assert build(new_name), f"{new_name} empty"
    print(f"NEW OK: {new_name}")

for new_name in ("quan_tam", "tinh_nghich"):
    shapes = build(new_name, t=2.0, k=1.0, speaking=True)
    assert shapes, f"{new_name} speaking empty"
    print(f"SPEAKING OK: {new_name}")

print("All expression geometry tests passed.")
