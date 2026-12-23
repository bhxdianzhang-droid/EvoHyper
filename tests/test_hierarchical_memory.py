from evohyper.methods.evohyper import HierarchicalMemory


def test_hierarchical_memory_promotion_and_bounds():
    mem = HierarchicalMemory(cap_work=60, cap_abs=40, cap_meta=25, enabled=True)
    for i in range(6):
        mem.update(f"Step {i}: intermediate equation x_{i} = {i * 10} verified by calculator and algebra check.")
    assert mem.compression_events >= 1
    assert mem.total_tokens <= mem.max_capacity + 40
    rendered = mem.render()
    assert len(rendered) > 0


def test_hierarchical_memory_fuse():
    m1 = HierarchicalMemory(cap_work=80, cap_abs=50, cap_meta=30)
    m2 = HierarchicalMemory(cap_work=80, cap_abs=50, cap_meta=30)
    m1.update("Analyst: x = 14")
    m2.update("Programmer: answer = 14 (python-verified)")
    fused = HierarchicalMemory.fuse(m1, m2, cap_work=80, cap_abs=50, cap_meta=30)
    assert "14" in fused.render()
    assert fused.compression_events >= 1
