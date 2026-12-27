from src.drift import calculate_psi, monitor_drift

def test_same_distribution_is_low_drift():
    ref = [1,2,3,4,5,6,7,8,9,10] * 10
    result = monitor_drift(ref, ref)
    assert result["psi"] < 0.01
    assert result["status"] == "STABLE"

def test_shifted_distribution_triggers_alert():
    result = monitor_drift([1,2,3,4,5] * 20, [30,31,32,33,34] * 20)
    assert result["alert"] is True
