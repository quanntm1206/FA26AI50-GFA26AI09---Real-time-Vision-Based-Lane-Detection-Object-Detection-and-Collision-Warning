from scripts.capture_quan_carla_wheel_visual import lateral_goal, paired_tick


def test_lateral_profiles_return_to_lane_and_approach_does_not_cross_target():
    assert all(lateral_goal(i, "stay") == 0 for i in range(80))
    assert lateral_goal(0, "cross_return") == 0
    assert lateral_goal(40, "cross_return") == 2.35
    assert lateral_goal(54, "cross_return") == 2.35
    assert lateral_goal(79, "cross_return") == 0
    assert max(lateral_goal(i, "approach") for i in range(80)) == 0.65


def test_paired_tick_rejects_timestamp_mismatch():
    from queue import Queue
    from types import SimpleNamespace
    from pytest import raises

    class World:
        def tick(self):
            return 17

    queues = {"onboard": Queue(), "third": Queue()}
    queues["onboard"].put(SimpleNamespace(frame=17, timestamp=1.0))
    queues["third"].put(SimpleNamespace(frame=17, timestamp=1.001))
    with raises(RuntimeError, match="timestamp mismatch"):
        paired_tick(World(), queues)
