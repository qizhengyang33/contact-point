from pathlib import Path

from tennis_contact.cpu import cpu_limit


def test_cpu_limit_is_read_from_the_container(tmp_path: Path) -> None:
    file = tmp_path / "cpu.max"
    assert cpu_limit(file) is None
    for text, limit in (("800000 100000\n", 8), ("50000 100000\n", 1), ("max 100000\n", None)):
        file.write_text(text)
        assert cpu_limit(file) == limit
