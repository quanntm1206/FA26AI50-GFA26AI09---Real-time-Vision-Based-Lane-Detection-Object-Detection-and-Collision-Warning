from geodepth.perception.vehicle_type import runtime_vehicle_type


def test_runtime_rule_thresholds_and_label_map():
    car = {"low": 0.8, "minibus_van": 0.1, "pickup": 0.05, "tall": 0.05}
    assert runtime_vehicle_type(car, "car", 60)["label"] == "low"
    assert runtime_vehicle_type(car, "car", 40) is None                      # box < 48 px
    assert runtime_vehicle_type({"low": 0.6, "minibus_van": 0.2, "pickup": 0.1, "tall": 0.1}, "car", 60) is None  # conf < 0.7
    truck = {"articulated_truck": 0.65, "pickup": 0.1, "single_unit_truck": 0.2, "work_van": 0.05}
    assert runtime_vehicle_type(truck, "truck", 60)["label"] == "heavy_truck"  # merged label, conf >= 0.6
    assert runtime_vehicle_type(None, "car", 60) is None
