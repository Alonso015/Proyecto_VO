"""Phase 2: upper-body poses with a star skeleton (I, T, L, V, O), without color.

  * Silhouette: background subtraction (MOG2). The background is learned with
    nobody in the frame (key 'b') and then frozen, so only the person is
    foreground. The camera exposure is fixed meanwhile (camera_settings.py).
  * Only the upper body (waist up) is used: the bottom of the image cuts the body.
  * Star skeleton (Fujiyoshi and Lipton, 1998): the extremities (head, hands)
    are the local maxima of the distance from the silhouette centroid to its
    contour. A stick goes from the centroid to each extremity.
  * Pose: direction of each stick, hand-hand distance (normalized by the head
    stick of the neutral pose) and two shape features:
      - the elbows: the outermost point of each side, when it is out from the body
        (not as far as the hands of a T) at shoulder height or higher (a star skeleton
        does not always mark the elbow). With the elbows up, an O has the forearms
        rising from the elbows towards the head; in a T there is only the horizontal
        arm between the hand and the body,
      - a hole in the silhouette above the body (contour hierarchy): the arms
        close a ring over the head (O), also when the elbows are not out.
  * A pose is confirmed when it is held for HOLD_FRAMES frames, and the arms
    must go back down (neutral pose) before the next one.
"""

import math
from collections import deque
import cv2
import numpy as np

# Processing scale (half resolution is faster)
SCALE = 0.5

# Frames used to learn the empty background
BG_FRAMES = 30

# MOG2 threshold (squared Mahalanobis distance): higher = less noise (default 16)
VAR_THRESHOLD = 25

# Minimum silhouette area (pixels, at processing scale)
MIN_BODY_AREA = 3000

# A pose is confirmed when it is the pose of at least HOLD_VOTES of the last
# HOLD_FRAMES frames (a vote, so one noisy frame does not reset it); the arms
# count as down again with NEUTRAL_VOTES of the last HOLD_FRAMES frames
HOLD_FRAMES = 10
HOLD_VOTES = 7
NEUTRAL_VOTES = 5

# Thresholds relative to the head stick length in the neutral pose
RAISED = 1.2       # an arm is raised above the head if its stick is longer than this
ARM_MIN = 1.0      # minimum stick length of an outstretched arm
ARMS_OPEN = 1.0    # minimum hand-hand distance for V and T
HOLE_MIN = 0.15    # minimum area of the hole of O (x ref^2): smaller gaps are not a ring
ARM_RISE = 0.25    # O: halfway from the elbow to the body the arm is this much above the elbow
ELBOW_OUT = 0.9    # an elbow sticks out this far from the centroid...
ELBOW_MAX = 1.8    # ...but not as far as a hand of a T
ELBOW_LOW = 0.3    # an elbow is not lower than this below the centroid (shoulder height)

BORDER = 6         # points this close to the bottom border are where the frame cuts the body

kernel = np.ones((5, 5), np.uint8)


def segment_body(bg, small):
    # Foreground with the frozen background (255 = foreground, 127 = shadow)
    small = cv2.GaussianBlur(small, (5, 5), 0)
    fg = bg.apply(small, learningRate=0)
    _, mask = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)

    # Morphology (Lab 3): opening removes noise, closing fills holes
    mask = cv2.erode(mask, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=4)
    mask = cv2.erode(mask, kernel, iterations=2)

    # Biggest blob (the person) and its holes (two-level hierarchy: outer contours
    # and the holes inside them)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    silhouette = np.zeros_like(mask)
    outer = [i for i in range(len(contours)) if hierarchy[0][i][3] < 0]
    if not outer:
        return silhouette, None, []
    index = max(outer, key=lambda i: cv2.contourArea(contours[i]))
    body = contours[index]
    if cv2.contourArea(body) < MIN_BODY_AREA:
        return silhouette, None, []
    holes = [contours[i] for i in range(len(contours)) if hierarchy[0][i][3] == index]
    cv2.drawContours(silhouette, [body], -1, 255, -1)
    cv2.drawContours(silhouette, holes, -1, 0, -1)
    return silhouette, body, holes


def find_extremities(contour, centroid, shape):
    # Star skeleton: local maxima of the centroid-contour distance
    points = contour[:, 0, :]
    n = len(points)
    d = np.linalg.norm(points - centroid, axis=1)

    # Smooth the distance signal (it is circular, so pad it with its own ends)
    k = max(n // 100, 1)
    d = np.convolve(np.concatenate([d[-k:], d, d[:k]]), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")

    # Points on the bottom border are not extremities (body cut by the frame);
    # the top and side borders are kept (hands raised out of the frame are still arms)
    h, w = shape
    d[points[:, 1] >= h - BORDER] = 0
    d = d.astype(np.float32)

    # Local maximum = equal to the maximum of its neighbourhood (1D dilation)
    win = max(n // 16, 1)
    padded = np.concatenate([d[-win:], d, d[:win]]).reshape(1, -1)
    local_max = cv2.dilate(padded, np.ones((1, 2 * win + 1), np.uint8))[0, win:-win]
    peaks = np.where((d >= local_max) & (d > d.mean()))[0]

    # A flat maximum gives several consecutive peaks: keep one
    extremities = []
    last = -2 * win
    for i in peaks:
        if i - last > win:
            extremities.append(i)
        last = i
    if len(extremities) > 1 and extremities[0] + n - extremities[-1] <= win:
        extremities.pop()
    return [(int(points[i][0]), int(points[i][1])) for i in extremities]


def make_stick(centroid, point):
    dx = point[0] - centroid[0]
    dy = centroid[1] - point[1]
    # Elevation: 90 = straight up, 0 = horizontal, -90 = straight down (side does not matter)
    elevation = math.degrees(math.atan2(dy, abs(dx)))
    if elevation > 65:
        direction = "UP"          # head or an arm above the head
    elif elevation > 25:
        direction = "DIAG_UP"     # arm up and open
    elif elevation > -25:
        direction = "SIDE"        # horizontal arm
    else:
        direction = None          # arm down (not used)
    return {"point": point, "length": math.hypot(dx, dy), "dx": dx, "direction": direction}


def pair(sticks):
    # Longest stick on the left and on the right, or None if a side is missing
    left = [s for s in sticks if s["dx"] < 0]
    right = [s for s in sticks if s["dx"] >= 0]
    if not left or not right:
        return None
    return max(left, key=lambda s: s["length"]), max(right, key=lambda s: s["length"])


def find_elbows(extremes, sticks, centroid, ref):
    """Elbows: the outermost point of each side, out from the body (but not as far as the
    hands of a T) and about shoulder height or higher. None unless both are found.
    (In a V or a T the outermost points may be the hands: the other checks tell them apart.)"""
    if extremes is None:
        return None
    for e in extremes:
        out = abs(e[0] - centroid[0])
        if not ELBOW_OUT * ref <= out <= ELBOW_MAX * ref or e[1] > centroid[1] + ELBOW_LOW * ref:
            return None
    return extremes


def classify_pose(sticks, ref, extremes, centroid, hole_top, top_at):
    """Return (pose, hands pair or None, elbows or None).
    extremes: outermost points of each side of the silhouette,
    hole_top: top y of the hole the arms close over the head (None if there is no hole),
    top_at(x): top y of the silhouette at column x (to see if the forearms rise, O)."""
    groups = {"UP": [], "DIAG_UP": [], "SIDE": []}
    for s in sticks:
        if s["direction"] in groups:
            groups[s["direction"]].append(s)

    # Scale of the body: head stick of the neutral pose (or the current top stick
    # until it is known: the user starts with the arms down)
    top = max(groups["UP"], key=lambda s: s["length"]) if groups["UP"] else None
    scale = ref or (top["length"] if top else None)

    # An outstretched arm is longer than the head stick; shorter sticks are the
    # shoulders or the hands hanging at the hips, not arms
    for direction in ("DIAG_UP", "SIDE"):
        groups[direction] = [s for s in groups[direction] if scale and s["length"] >= ARM_MIN * scale]
        for s in sticks:
            if s["direction"] == direction and s not in groups[direction]:
                s["direction"] = None
    side = groups["SIDE"]

    if ref is None:
        # Not calibrated yet: only the neutral pose (it gives the reference)
        return ("NEUTRAL" if not side and not groups["DIAG_UP"] else None), None, None

    # Raised arms: upward sticks clearly longer than the head stick (or cut by the top border)
    raised = [s for s in groups["UP"] + groups["DIAG_UP"] if s["length"] > RAISED * ref or s["point"][1] <= 2]
    up_pair, side_pair = pair(raised), pair(side)

    def distance(hands):
        return math.dist(hands[0]["point"], hands[1]["point"]) / ref

    def forearms_rise(elbows):
        # O: halfway from each elbow to the body, the silhouette is well above the elbow
        # (the forearm goes up to the head). In a T it is only the horizontal arm
        for e in elbows:
            middle = int((e[0] + centroid[0]) / 2)
            if e[1] - top_at(middle) < ARM_RISE * ref:
                return False
        return True

    upward = [s for s in sticks if s["direction"] in ("UP", "DIAG_UP")]
    is_v = up_pair and all(s["direction"] == "DIAG_UP" for s in up_pair) and distance(up_pair) > ARMS_OPEN

    # Elbows up and out (shoulder height or higher)
    elbows = find_elbows(extremes, sticks, centroid, ref)

    if hole_top is not None:
        # Ring over the head (only the arms closed over the head make a hole there)
        return "O", None, elbows
    if is_v:
        # (in a V the outermost points are the hands: they can look like elbows)
        return "V", up_pair, None
    if elbows is not None and forearms_rise(elbows):
        # Elbows up and out, forearms going up to the head: the arms are bent over the
        # head (hands together, maybe resting on it)
        return "O", None, elbows
    if side_pair and distance(side_pair) > ARMS_OPEN:
        return "T", side_pair, None
    if raised and len(side) == 1:
        return "L", None, None
    if up_pair:
        return "I", up_pair, None
    if raised:
        return "I", None, None
    if not side and not groups["DIAG_UP"]:
        return "NEUTRAL", None, None
    return None, None, None


def full(p):
    # Point at processing scale -> point in the full frame
    return int(p[0] / SCALE), int(p[1] / SCALE)


class PoseDetector:
    def __init__(self):
        self.bg = None            # background model (None until 'b' is pressed)
        self.learn_count = 0      # frames left to learn the background
        self.mask = None          # last silhouette (to show it)
        self.ref = None           # head stick length in the neutral pose (scale of the body)
        self.history = deque(maxlen=HOLD_FRAMES)   # poses of the last frames
        self.candidate = None     # most voted pose of the last frames
        self.armed = True         # False until the arms go back to NEUTRAL
        self.last_pose = None     # last confirmed pose

    def learn_background(self):
        # Learn a new background (nobody has to be in the frame)
        self.bg = cv2.createBackgroundSubtractorMOG2(varThreshold=VAR_THRESHOLD, detectShadows=True)
        self.learn_count = BG_FRAMES
        self.ref = None

    def process(self, frame):
        """Detect the pose in this frame, draw it and return the confirmed pose (or None)."""
        small = cv2.resize(frame, None, fx=SCALE, fy=SCALE)

        if self.bg is None or self.learn_count > 0:
            self.mask = np.zeros(small.shape[:2], np.uint8)
            if self.bg is None:
                text = "Press 'b' with nobody in the frame"
            else:
                self.bg.apply(cv2.GaussianBlur(small, (5, 5), 0), learningRate=-1)
                self.learn_count -= 1
                text = f"Learning background... {self.learn_count}"
            cv2.putText(frame, text, (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            return None

        self.mask, body, holes = segment_body(self.bg, small)

        pose = None
        if body is not None:
            M = cv2.moments(body)
            centroid = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])
            sticks = [make_stick(centroid, p) for p in find_extremities(body, centroid, small.shape[:2])]

            # Outermost point of each side (not near the bottom border, where the body is cut).
            # Of the points almost as far out, the lowest one: on a vertical forearm (U)
            # it is the elbow, not the hand
            ups = [s["length"] for s in sticks if s["direction"] == "UP"]
            scale = self.ref or (max(ups) if ups else 0)
            points = body[:, 0, :]
            points = points[points[:, 1] < small.shape[0] - BORDER]
            extremes = None
            if len(points):
                tol = 0.1 * scale
                left = points[points[:, 0] <= points[:, 0].min() + tol]
                right = points[points[:, 0] >= points[:, 0].max() - tol]
                extremes = (left[left[:, 1].argmax()], right[right[:, 1].argmax()])

            # Hole above the centroid, big enough: the arms close a ring over the head
            ring = []
            for hole in holes:
                Mh = cv2.moments(hole)
                if Mh["m00"] > 0 and Mh["m00"] >= HOLE_MIN * scale ** 2 and Mh["m01"] / Mh["m00"] < centroid[1]:
                    ring.append(hole)

            hole_top = min(int(hole[:, 0, 1].min()) for hole in ring) if ring else None

            def top_at(x):
                # Top of the silhouette at column x
                column = body[:, 0, :][np.abs(body[:, 0, 0] - x) <= max(0.1 * scale, 2)]
                return int(column[:, 1].min()) if len(column) else small.shape[0]

            pose, hands, elbows = classify_pose(sticks, self.ref, extremes, centroid, hole_top, top_at)
            hands_dist = math.dist(hands[0]["point"], hands[1]["point"]) / self.ref if hands and self.ref else None

            # Scale of the body: head stick in the neutral pose (smoothed), only measured
            # with the whole body inside the frame (not while walking in)
            x, y, w, h = cv2.boundingRect(body)
            inside = x > 2 and y > 2 and x + w < small.shape[1] - 2
            head = max(ups) if ups else None
            upward = [s["length"] for s in sticks if s["direction"] in ("UP", "DIAG_UP")]
            if pose == "NEUTRAL" and inside and head:
                self.ref = head if self.ref is None else 0.9 * self.ref + 0.1 * head

            # Debug: head stick relative to the reference (> RAISED means arms above the head)
            if upward and self.ref:
                cv2.putText(frame, f"Top stick: {max(upward) / self.ref:.2f} x ref (raised > {RAISED})", (20, 345),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Elbows (orange): the star skeleton does not find them
            if elbows is not None:
                for e in elbows:
                    p = full(e)
                    cv2.circle(frame, p, 10, (0, 140, 255), -1)
                    cv2.putText(frame, "ELBOW", (p[0] + 12, p[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)

            # Ring of O and X (magenta)
            for hole in ring:
                cv2.polylines(frame, [(hole / SCALE).astype(np.int32)], True, (255, 0, 255), 3)

            # Star skeleton: a stick from the centroid to each extremity
            c = full(centroid)
            for s in sticks:
                # Arms/head cyan, ignored sticks (shoulders, hands down) gray
                color = (255, 255, 0) if s["direction"] else (128, 128, 128)
                p = full(s["point"])
                cv2.line(frame, c, p, color, 3)
                cv2.circle(frame, p, 10, (0, 0, 255), -1)
                cv2.putText(frame, s["direction"] or "-", (p[0] + 12, p[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.circle(frame, c, 10, (0, 255, 0), -1)

            # Distance between the hands
            if hands and hands_dist:
                p, q = full(hands[0]["point"]), full(hands[1]["point"])
                cv2.line(frame, p, q, (0, 255, 255), 2)
                mid = ((p[0] + q[0]) // 2, (p[1] + q[1]) // 2 - 10)
                cv2.putText(frame, f"{hands_dist:.2f}", mid, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

            # Tracker: bounding box of the body
            cv2.rectangle(frame, full((x, y)), full((x + w, y + h)), (0, 255, 0), 2)

        # Vote over the last HOLD_FRAMES frames
        self.history.append(pose)
        votes = [p for p in self.history if p is not None]
        self.candidate = max(set(votes), key=votes.count) if votes else None

        confirmed = None
        if self.history.count("NEUTRAL") >= NEUTRAL_VOTES:
            self.armed = True
        elif self.candidate and self.armed and self.history.count(self.candidate) >= HOLD_VOTES:
            confirmed = self.candidate
            self.last_pose = self.candidate
            self.armed = False
            self.history.clear()

        cv2.putText(frame, f"Pose: {pose or '-'}", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
        if self.last_pose:
            cv2.putText(frame, f"Spell: {self.last_pose}", (20, 225), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        if not self.armed:
            cv2.putText(frame, "Arms down to cast again", (20, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        if self.ref is None:
            cv2.putText(frame, "Stand with arms down", (20, 305), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        return confirmed
