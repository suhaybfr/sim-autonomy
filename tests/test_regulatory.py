import pytest

import config as C
from control.regulatory import N_GONE, SignLatch, parse_label


def det(name, conf=0.9, h=50):
    return dict(name=name, conf=conf, box=(100, 100, 140, 100 + h))


def feed(latch, dets, n, t0=0.0, v=0.5):
    s = None
    for i in range(n):
        s = latch.update(dets, t0 + i * C.DT, v)
    return s


def test_parse_matches_pi_logic():
    assert parse_label("Speed Limit 30") == ("speed", 30)
    assert parse_label("Speed Limit 120") == ("speed", 120)
    assert parse_label("Red Light") == ("red", None)
    assert parse_label("Green Light") == ("green", None)
    assert parse_label("Stop") == ("stop", None)
    for name in C.CLASS_NAMES.values():
        assert parse_label(name)[0] is not None


def test_starts_unlimited_like_the_pi():
    s = SignLatch().state()
    assert s["limit"] == 120 and s["v_sign"] == pytest.approx(C.V_MAX)


def test_debounce_needs_n_consecutive_frames():
    L = SignLatch()
    feed(L, [det("Speed Limit 30")], C.DEBOUNCE_N - 1)
    assert L.limit == 120
    L.update([], 1.0, 0.5)                      # a gap resets the count
    feed(L, [det("Speed Limit 30")], C.DEBOUNCE_N - 1)
    assert L.limit == 120
    L.update([det("Speed Limit 30")], 2.0, 0.5)
    assert L.limit == 30 and L.v_sign == pytest.approx(0.25)


def test_low_confidence_ignored():
    L = SignLatch()
    feed(L, [det("Speed Limit 30", conf=C.YOLO_CONF - 0.01)], 10)
    assert L.limit == 120


def test_no_detection_keeps_latched_value():
    L = SignLatch()
    feed(L, [det("Speed Limit 40")], 3)
    feed(L, [], 50)
    assert L.limit == 40


def test_red_then_green_restores_previous_limit():
    L = SignLatch()
    feed(L, [det("Speed Limit 50")], 3)
    s = feed(L, [det("Red Light")], 3)
    assert s["v_sign"] == 0 and s["mode"] == "red"
    feed(L, [], 20)
    assert L.v_sign == 0                          # red stays latched with nothing in view
    s = feed(L, [det("Green Light")], 3)
    assert s["mode"] == "normal" and s["limit"] == 50 and s["v_sign"] == pytest.approx(50 * C.ALPHA_SCALE)


def test_red_has_priority_over_speed_sign_in_same_frame():
    L = SignLatch()
    s = feed(L, [det("Speed Limit 80", h=90), det("Red Light", h=40)], 3)
    assert s["mode"] == "red"


def test_stop_wait_resume_and_ignore_until_out_of_frame():
    L = SignLatch()
    feed(L, [det("Speed Limit 30")], 3)
    s = feed(L, [det("Stop")], 3, t0=0.0, v=0.4)
    assert s["mode"] == "stop" and s["v_sign"] == 0
    feed(L, [det("Stop")], 10, t0=1.0, v=0.3)                 # still braking: the wait has not started
    assert L.mode == "stop"
    feed(L, [det("Stop")], int(C.STOP_SIGN_WAIT_S / C.DT) + 1, t0=2.0, v=0.0)   # at rest for 2 s
    assert L.mode == "normal" and L.limit == 30 and L.ignore_stop
    s = feed(L, [det("Stop")], 20, t0=5.0, v=0.2)            # still in view after resuming: ignored
    assert s["mode"] == "normal"
    feed(L, [], N_GONE, t0=7.0)                               # leaves the frame -> re-armed
    assert not L.ignore_stop
    s = feed(L, [det("Stop")], 3, t0=9.0)
    assert s["mode"] == "stop"


def test_range_mode_brakes_to_the_line_and_proceeds_if_too_late():
    from control.regulatory import FY, LINE_BEFORE, STOP_MARGIN
    h_far = int(round(FY * C.SIGN_FACE_H / 3.5))          # red light 3.5 m ahead -> line ~1.8 m ahead
    L = SignLatch(latch_mode="range")
    s = feed(L, [det("Red Light", h=h_far)], 3, v=0.5)
    assert s["mode"] == "red" and 0 < s["v_sign"] < 0.25 * 10    # braking profile, not an instant 0
    d0 = s["d_line"]
    assert d0 == pytest.approx(FY * C.SIGN_FACE_H / h_far - LINE_BEFORE["red"] - STOP_MARGIN, abs=0.05)
    s = L.update([], 1.0, 0.4, v_cmd=0.4)                 # no detection: dead-reckon with the commanded speed
    assert s["d_line"] < d0
    L.d_line = 0.0
    assert L.v_sign == 0.0                                # at the line -> stop
    # red first seen 0.95 m from the light (its line, 1.0 m before it, is already behind) at 0.9 m/s: cannot stop -> proceed
    L2 = SignLatch(latch_mode="range")
    s = feed(L2, [det("Red Light", h=int(FY * C.SIGN_FACE_H / 0.95))], 3, v=0.9)
    assert s["mode"] == "normal" and "too late" in L2.events[-1][1]


def test_range_mode_speed_limits_apply_at_the_sign():
    from control.regulatory import FY
    h = lambda d: int(round(FY * C.SIGN_FACE_H / d))
    L = SignLatch(latch_mode="range")
    feed(L, [det("Speed Limit 30", h=h(2.0))], 3)
    assert L.limit == 30 or L.pending
    L = SignLatch(latch_mode="range")
    L.limit = 30.0
    s = feed(L, [det("Speed Limit 70", h=h(2.0))], 3, v=0.25)       # higher limit 2 m ahead: not yet
    assert s["limit"] == 30 and s["pending"][0][0] == 70 and s["v_sign"] == pytest.approx(30 * C.ALPHA_SCALE)
    for i in range(int(2.0 / (0.25 * C.DT)) + 2):                     # drive past it (sign out of view)
        s = L.update([], 1.0 + i * C.DT, 0.25, v_cmd=0.25)
    assert s["limit"] == 70 and not s["pending"]
    L2 = SignLatch(latch_mode="range")                               # lower limit 3 m ahead
    s = feed(L2, [det("Speed Limit 30", h=h(3.0))], 3, v=0.9)
    assert s["limit"] == 120 and s["v_sign"] == pytest.approx(C.V_MAX)   # too far to need braking yet
    d = s["pending"][0][1]
    t = 1.0
    while d > 0.3:                                                    # dead-reckon towards the sign at 0.9 m/s
        s = L2.update([], t, 0.9, v_cmd=0.9)
        d, t = s["pending"][0][1], t + C.DT
    assert 30 * C.ALPHA_SCALE < s["v_sign"] < 0.9                      # braking so it reaches 0.25 m/s at the sign


def test_range_mode_queues_signs_and_ignores_truncated_boxes():
    from control.regulatory import FY
    h = lambda d: int(round(FY * C.SIGN_FACE_H / d))
    L = SignLatch(latch_mode="range")
    L.limit = 110.0
    feed(L, [det("Speed Limit 30", h=h(1.5)), det("Speed Limit 70", h=h(3.0))], 3, v=0.5)   # 30 is closer -> latched first
    feed(L, [det("Speed Limit 70", h=h(2.9))], 3, t0=1.0, v=0.5)                           # then 70 is queued behind it
    assert [p[0] for p in L.pending] == [30, 70]
    # a box cut by the top of the frame must not push the range up
    d_before = L.pending[0][1]
    cut = dict(name="Speed Limit 30", conf=0.9, box=(300, 0, 340, 20))
    L.update([cut], 2.0, 0.5, v_cmd=0.5)
    assert L.pending[0][1] <= d_before
    for i in range(200):
        L.update([], 3.0 + i * C.DT, 0.5, v_cmd=0.5)
    assert L.limit == 70 and not L.pending                                                  # applied in order


def test_nearest_light_wins_over_a_far_red_one():
    L = SignLatch()
    s = feed(L, [det("Green Light", h=80), det("Red Light", h=25)], 5)    # near green, far red
    assert s["mode"] == "normal"
    s = feed(L, [det("Red Light", h=40)], 3, t0=1.0)                       # the near light has passed; far one is red
    assert s["mode"] == "red"


def test_red_seen_after_the_stop_line_is_ignored():
    from control.regulatory import FY
    L = SignLatch(latch_mode="range")
    h = int(FY * C.SIGN_FACE_H / 0.6)            # light 0.6 m ahead -> its stop line (1.0 m before it) is 0.4 m behind
    s = feed(L, [det("Red Light", h=h)], 3, v=0.9)
    assert s["mode"] == "normal" and "too late" in L.events[-1][1]


def test_red_light_cut_by_top_of_image_means_past_the_line():
    L = SignLatch(latch_mode="range")
    cut = dict(name="Red Light", conf=0.9, box=(500, 0, 540, 60))      # touches the top edge: very close
    s = feed(L, [cut], 3, v=0.9)
    assert s["mode"] == "normal"


def test_far_lights_ignored_and_creep_when_light_not_visible():
    from control.regulatory import V_CREEP_LIGHT
    L = SignLatch(latch_mode="range")
    s = feed(L, [det("Red Light", h=20)], 5)               # ~5.7 m away: too far to act on
    assert s["mode"] == "normal"
    s = feed(L, [det("Red Light", h=50)], 3, t0=1.0, v=0.4)
    assert s["mode"] == "red"
    L.d_line = 0.0
    s = feed(L, [], int(2.0 / C.DT) + 2, t0=2.0, v=0.0)   # stopped, no light visible for > 2 s
    assert L.creep and s["v_sign"] == pytest.approx(V_CREEP_LIGHT)


def test_two_signs_in_view_are_both_read_and_queued():
    from control.regulatory import FY
    h = lambda d: int(round(FY * C.SIGN_FACE_H / d))
    L = SignLatch(latch_mode="range")
    L.limit = 70.0
    s = feed(L, [det("Speed Limit 50", h=h(1.2)), det("Speed Limit 30", h=h(2.5))], 3, v=0.4)
    assert [p[0] for p in s["pending"]] == [50, 30]
    # the near 50 leaves the frame; a SECOND 50 sign farther away must not drag the pending 50's distance out
    d50 = L.pending[0][1]
    L.update([det("Speed Limit 50", h=h(3.5))], 1.0, 0.4, v_cmd=0.4)
    assert L.pending[0][1] <= d50 + 0.03


def test_speed_sign_cut_by_the_frame_is_not_read():
    L = SignLatch()
    cut = dict(name="Speed Limit 10", conf=0.9, box=(300, 0, 400, 160))
    s = feed(L, [cut], 5)
    assert s["limit"] == 120


def test_red_just_ahead_of_the_line_is_obeyed_despite_range_error():
    """Regression (track 2002): range said the line was 0.34 m behind, it was 0.14 m ahead, at 0.24 m/s -> must stop."""
    from control.regulatory import FY, LINE_BEFORE, STOP_MARGIN
    z = 1.37
    L = SignLatch(latch_mode="range")
    s = feed(L, [det("Red Light", h=int(FY * C.SIGN_FACE_H / z))], 3, v=0.24)
    assert s["mode"] == "red"


def test_far_green_does_not_release_a_red_stop():
    """Regression (Phase 7, track 2002): stopped at a near red, the near light is briefly missed while a FARTHER light is
    green -> must stay stopped; the near light turning green releases."""
    L = SignLatch(latch_mode="range")
    s = feed(L, [det("Red Light", h=110)], 3, v=0.0)
    assert s["mode"] == "red"
    s = feed(L, [det("Green Light", h=45)], 6, t0=1.0, v=0.0)          # near red missed, far green seen
    assert s["mode"] == "red"
    s = feed(L, [det("Green Light", h=108)], 3, t0=2.0, v=0.0)         # the near light turns green
    assert s["mode"] == "normal"


def test_lower_limit_wins_when_two_signs_are_confirmed_together():
    for order in ((30, 80), (80, 30)):
        L = SignLatch()
        for i in range(3):
            L.update([dict(name=f"Speed Limit {v}", conf=0.9, box=[100 + v, 100, 160 + v, 160]) for v in order], i * C.DT, 0.5)
        assert L.limit == 30
