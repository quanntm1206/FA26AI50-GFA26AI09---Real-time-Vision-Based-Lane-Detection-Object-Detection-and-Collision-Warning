package com.fa26ai71.adas.marking

/** A detector box in the pixels of the lane coordinates (bitmap pixels), as the occlusion rule needs it. */
data class OcclusionBox(
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val score: Float,
    val className: String,
)

/**
 * Occlusion-aware lanes (app_fps_protocol_v1 amendment 4b, candidate O1, extra `lane_occlusion=on`): a lane must not be drawn over a
 * vehicle in front of it, and a row-anchor lane that "finds" a marking on the body of a neighbouring vehicle is a false lane.
 * Only vehicle boxes count: class in [VEHICLE_CLASSES] (as tracks.csv writes them) and score >= [MIN_CONF]. A point is inside a box
 * when x1 <= x <= x2 and y1 <= y <= y2. Per lane, walking the points in the order given (bottom row up, as the decoder outputs them):
 *  1. the lane is dropped when at least [DROP_SHARE] of its points are inside vehicle boxes;
 *  2. otherwise, at the first point inside a box the lane is truncated at the bottom edge (y2) of that box: points inside boxes and
 *     every point from the first inside point on are dropped, and so is any earlier point at or above that bottom edge (a lane that
 *     runs beside the box and enters from the side). When the first inside point lies in several boxes the lowest bottom edge
 *     (largest y2) is used;
 *  3. a lane left without points is dropped.
 * Lanes without a point inside a box are returned as they are, in their order; without vehicle boxes the input is returned unchanged.
 *
 * Which boxes: AdasPipeline passes the detector result of the SAME input frame when the detector ran on it (sync lane mode, lane
 * computed in the same process() call), otherwise the LATEST detector result (frames where the detector is skipped by det_schedule,
 * and async lane mode, where the lane thread has no detector result of its own frame). Applied after [LaneRowFilter] and before
 * [LaneCleaner]. Mirrored in scripts/phone/lane_mirror.py (lane_occlusion).
 */
object LaneOcclusion {
    val VEHICLE_CLASSES: Set<String> = setOf("car", "truck", "bus", "motorcycle")
    const val MIN_CONF = 0.3f
    const val DROP_SHARE = 0.5

    /** The boxes the rule uses: vehicle class and score >= [MIN_CONF]. */
    fun vehicleBoxes(boxes: List<OcclusionBox>): List<OcclusionBox> =
        boxes.filter { it.className in VEHICLE_CLASSES && it.score >= MIN_CONF }

    fun apply(lanes: List<List<Pair<Float, Float>>>, boxes: List<OcclusionBox>): List<List<Pair<Float, Float>>> {
        val veh = vehicleBoxes(boxes)
        if (veh.isEmpty()) return lanes
        return lanes.mapNotNull { applyLane(it, veh) }
    }

    private fun contains(b: OcclusionBox, x: Float, y: Float): Boolean = x >= b.x1 && x <= b.x2 && y >= b.y1 && y <= b.y2

    private fun applyLane(pts: List<Pair<Float, Float>>, veh: List<OcclusionBox>): List<Pair<Float, Float>>? {
        if (pts.isEmpty()) return null
        var inside = 0
        var first = -1
        for (i in pts.indices) {
            if (veh.any { contains(it, pts[i].first, pts[i].second) }) {
                inside++
                if (first < 0) first = i
            }
        }
        if (first < 0) return pts
        if (inside >= DROP_SHARE * pts.size) return null
        val cut = veh.filter { contains(it, pts[first].first, pts[first].second) }.maxOf { it.y2 }
        return pts.subList(0, first).filter { it.second > cut }.ifEmpty { null }
    }
}
