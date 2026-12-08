from download_history import month_range


def test_month_range_is_inclusive() -> None:
    assert month_range("2024-11", "2025-02") == ["2024-11", "2024-12", "2025-01", "2025-02"]
