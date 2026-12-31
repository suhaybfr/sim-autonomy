"""Real-road steering: the drawn turns must agree with the angles."""
import numpy as np
import pytest

import real_steering as R


@pytest.mark.parametrize("degrees, side", [(0, 0), (12, 1), (-12, -1)])
def test_path_bends_the_way_the_wheel_turns(degrees, side):
    path = R.path_on_road(degrees, 0.0, 1)
    near, far = path[0], path[len(R.AHEAD) - 1]
    assert near[1] > far[1] > R.HORIZON                        # starts at the car, ends below the horizon
    assert np.sign(round((far[0] - near[0]) / 5)) == side


def test_demo_clip_is_never_used_for_training():
    assert not set(R.CLIP) & set(R.VAL)
    assert R.VAL.start - R.GAP >= R.CLIP.stop + R.GAP
