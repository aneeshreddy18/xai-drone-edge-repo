"""Fast unit tests: no model files, no network."""

from types import SimpleNamespace

import numpy as np
import pytest

from edgexai.compare import cluster_bootstrap_ci
from edgexai.detector import box_iou, letterbox, match_detections, nms_detections, postprocess, split_output, to_blob
from edgexai.explain.drise import rise_mask, target_scores
from edgexai.explain.eigencam import eigencam_level
from edgexai.explain.graph import find_head_inputs
from edgexai.explain.metrics import agreement, deletion_auc, local_window, localisation, spearman, topk_iou
from edgexai.quantize import head_exclusions


def _fake_model(names):
    return SimpleNamespace(graph=SimpleNamespace(node=[SimpleNamespace(name=n, input=[f"in_{n}"]) for n in names]))


def test_letterbox_geometry():
    img = np.zeros((300, 500, 3), np.uint8)
    out, info = letterbox(img, (640, 640))
    assert out.shape == (640, 640, 3)
    x0, y0, x1, y1 = info.valid
    assert (x1 - x0, y1 - y0) == (640, 384) and x0 == 0 and y0 == 128
    assert info.valid_mask().sum() == 640 * 384
    blob = to_blob(out)
    assert blob.shape == (1, 3, 640, 640) and blob.dtype == np.float32 and blob.max() <= 1.0


def _raw(box_xywh, cls, nc=3, conf=0.9, a=5):
    out = np.zeros((1, 4 + nc, a), np.float32)
    out[0, :4, 0] = box_xywh
    out[0, 4 + cls, 0] = conf
    return out


def test_postprocess_maps_back_to_original_coordinates():
    img = np.zeros((300, 500, 3), np.uint8)
    _, info = letterbox(img, (640, 640))  # ratio 1.28, top pad 128
    out = _raw([320, 320, 64, 64], cls=1)  # centre of the padded image
    d = postprocess(out, info, conf=0.25)
    assert len(d) == 1 and d.classes[0] == 1
    np.testing.assert_allclose(d.boxes[0], [(288) / 1.28, (288 - 128) / 1.28, 352 / 1.28, (352 - 128) / 1.28], atol=1.0)


def test_nms_is_class_aware():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [1, 1, 11, 11]], np.float32)
    scores = np.zeros((3, 2), np.float32)
    scores[0, 0], scores[1, 0], scores[2, 1] = 0.9, 0.8, 0.7
    b, s, c = nms_detections(boxes, scores, conf=0.25, iou=0.5)
    assert sorted(c.tolist()) == [0, 1]  # same-class duplicate removed, other class kept


def test_match_detections_one_to_one_and_class_sensitive():
    ref_b = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], np.float32)
    ref_c = np.array([0, 1])
    test_b = np.array([[1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    assert match_detections(ref_b, ref_c, test_b, np.array([0, 0])).tolist() == [0, -1]  # 2nd has wrong class
    assert match_detections(ref_b, ref_c, test_b, np.array([0, 1])).tolist() == [0, 1]
    assert match_detections(ref_b, ref_c, np.zeros((0, 4)), np.zeros(0)).tolist() == [-1, -1]


def test_spearman_and_topk():
    a = np.random.default_rng(0).random((20, 20))
    assert spearman(a, a) == pytest.approx(1.0)
    assert spearman(a, -a) == pytest.approx(-1.0)
    assert topk_iou(a, a, 0.1) == 1.0
    b = np.zeros_like(a)
    b[:, :2] = 1.0
    a2 = np.zeros_like(a)
    a2[:, -2:] = 1.0
    assert topk_iou(a2, b, 0.1) == 0.0


def test_agreement_identical_maps():
    m = np.random.default_rng(1).random((640, 640)).astype(np.float32)
    r = agreement(m, m, np.array([100, 100, 130, 120], np.float32), (0, 0, 640, 640))
    assert r["spearman"] == pytest.approx(1.0) and r["iou5"] == 1.0 and r["iou20_local"] == 1.0


def test_local_window_clipped_to_valid():
    w = local_window(np.array([0, 130, 10, 140]), (0, 128, 640, 512))
    assert w[0] >= 0 and w[1] >= 128 and w[2] <= 640 and w[3] <= 512


def test_deletion_auc_separates_good_and_random_maps():
    """Fake detector whose score is the mean brightness inside the target box."""
    h = w = 64
    box = np.array([20, 20, 36, 36], np.float32)
    blob = np.ones((1, 3, h, w), np.float32)

    def forward(x):
        score = float(x[0, :, 20:36, 20:36].mean())
        out = np.zeros((1, 5, 1), np.float32)
        out[0, :4, 0] = [28, 28, 16, 16]
        out[0, 4, 0] = score
        return out

    good = np.zeros((h, w), np.float32)
    good[20:36, 20:36] = 1.0
    rand = np.random.default_rng(0).random((h, w)).astype(np.float32)
    auc_good, curve = deletion_auc(forward, blob, good, box, 0, mults=(0, 0.5, 1, 2))
    auc_rand, _ = deletion_auc(forward, blob, rand, box, 0, mults=(0, 0.5, 1, 2))
    assert curve[0] == pytest.approx(1.0) and auc_good < auc_rand


def test_localisation_peak_and_enrichment():
    m = np.zeros((100, 100), np.float32)
    m[50, 50] = 1.0
    r = localisation(m, np.array([45, 45, 55, 55]), valid_area=100 * 100)
    assert r["pointing"] == 1.0 and r["energy_ratio"] == pytest.approx(100.0)  # all mass in 1% of the area


def test_rise_mask_properties():
    m = rise_mask(np.random.default_rng(0), 128, 160, 16, 0.5)
    assert m.shape == (128, 160) and 0.0 <= m.min() and m.max() <= 1.0
    assert 0.3 < float(np.mean([rise_mask(np.random.default_rng(i), 64, 64, 8, 0.5).mean() for i in range(20)])) < 0.7


def test_target_scores_prefers_matching_box_and_class():
    out = np.zeros((1, 6, 2), np.float32)  # 2 anchors, 2 classes
    out[0, :4, 0], out[0, 4, 0] = [10, 10, 10, 10], 0.9
    out[0, :4, 1], out[0, 5, 1] = [40, 40, 10, 10], 0.8
    s = target_scores(out, np.array([[5, 5, 15, 15]], np.float32), np.array([0]))
    assert s[0] == pytest.approx(0.9, abs=1e-3)
    s2 = target_scores(out, np.array([[5, 5, 15, 15]], np.float32), np.array([1]))
    assert s2[0] < 0.01


def test_eigencam_peaks_on_the_shared_blob():
    rng = np.random.default_rng(0)
    act = rng.normal(0, 0.05, (16, 20, 20)).astype(np.float32)
    act[:, 5:8, 12:15] += 2.0 * rng.random((16, 1, 1)).astype(np.float32) + 1.0
    cam = eigencam_level(act)
    assert cam.shape == (20, 20) and cam.max() == pytest.approx(1.0)
    iy, ix = np.unravel_index(cam.argmax(), cam.shape)
    assert 5 <= iy < 8 and 12 <= ix < 15


def test_head_exclusions_keep_backbone_and_early_head_blocks_quantised():
    names = [
        "/model.0/conv/Conv", "/model.15/cv2/act/Mul",
        "/model.22/cv2.0/cv2.0.0/conv/Conv", "/model.22/cv2.0/cv2.0.1/act/Mul",
        "/model.22/cv2.0/cv2.0.2/Conv", "/model.22/cv3.1/cv3.1.2/Conv",
        "/model.22/dfl/conv/Conv", "/model.22/Concat_3", "/model.22/Sigmoid",
    ]  # fmt: skip
    ex = set(head_exclusions(_fake_model(names), "decode"))
    assert ex == {"/model.22/cv2.0/cv2.0.2/Conv", "/model.22/cv3.1/cv3.1.2/Conv", "/model.22/dfl/conv/Conv", "/model.22/Concat_3", "/model.22/Sigmoid"}
    assert head_exclusions(_fake_model(names), "none") == []
    assert len(head_exclusions(_fake_model(names), "head")) == 7


def test_find_head_inputs_orders_p3_p4_p5():
    m = _fake_model(["/model.22/cv2.2/cv2.2.0/conv/Conv", "/model.22/cv2.0/cv2.0.0/conv/Conv", "/model.22/cv2.1/cv2.1.0/conv/Conv"])
    assert find_head_inputs(m) == ["in_/model.22/cv2.0/cv2.0.0/conv/Conv", "in_/model.22/cv2.1/cv2.1.0/conv/Conv", "in_/model.22/cv2.2/cv2.2.0/conv/Conv"]
    with pytest.raises(RuntimeError):
        find_head_inputs(_fake_model(["/model.0/conv/Conv"]))


def test_cluster_bootstrap_ci_brackets_mean():
    vals = np.r_[np.full(10, 0.2), np.full(10, 0.8)]
    groups = np.r_[np.zeros(10), np.ones(10)]
    m, lo, hi = cluster_bootstrap_ci(vals, groups, n=500)
    assert m == pytest.approx(0.5) and lo <= m <= hi
    assert np.isnan(cluster_bootstrap_ci(np.array([np.nan]), np.array([0]))[0])


def test_box_iou_basic():
    a = np.array([[0, 0, 10, 10]], np.float32)
    assert box_iou(a, a)[0, 0] == pytest.approx(1.0)
    assert box_iou(a, np.array([[20, 20, 30, 30]], np.float32))[0, 0] == 0.0
    b, s = split_output(np.array([[[10.0], [10.0], [4.0], [6.0], [0.5]]], np.float32))
    np.testing.assert_allclose(b[0], [8, 7, 12, 13])
