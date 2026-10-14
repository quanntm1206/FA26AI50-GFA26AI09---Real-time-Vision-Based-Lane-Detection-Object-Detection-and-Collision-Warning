package com.fa26ai71.adas.proto

import org.json.JSONObject

enum class BenchTask(val wire: String) {
    OBJECT("object"),
    LANE_CLRNET("lane_clrnet"),
    LANE_UFLD("lane_ufld"),
    RANGE("range"),
    VTYPE("vtype"),
    LANE_EVENTS("lane_events"),
    ;

    companion object {
        fun fromWire(raw: String): BenchTask =
            entries.firstOrNull { it.wire == raw }
                ?: throw IllegalArgumentException("unknown task: $raw")
    }
}

data class BenchRangeBox(
    val cls: String,
    val x1: Double,
    val y1: Double,
    val x2: Double,
    val y2: Double,
)

data class BenchVtBox(
    val cls: String,
    val x1: Double,
    val y1: Double,
    val x2: Double,
    val y2: Double,
)

data class BenchItem(
    val id: String,
    val file: String,
    val tasks: List<BenchTask>,
    val fy: Double? = null,
    val rangeBoxes: List<BenchRangeBox> = emptyList(),
    val vtBoxes: List<BenchVtBox> = emptyList(),
    val tMs: Long? = null,
)

data class BenchManifest(
    val set: String,
    val items: List<BenchItem>,
    val cameraProfile: CameraProfile? = null,
) {
    companion object {
        fun parse(json: String): BenchManifest {
            val root = JSONObject(json)
            val set = root.optString("set", "").trim()
            require(set.isNotEmpty()) { "missing field: set" }
            require(root.has("items")) { "missing field: items" }
            val arr = root.getJSONArray("items")
            require(arr.length() > 0) { "items empty" }
            val items = ArrayList<BenchItem>(arr.length())
            for (i in 0 until arr.length()) {
                items.add(parseItem(arr.getJSONObject(i), i))
            }
            val cam = if (root.has("camera_profile") && !root.isNull("camera_profile")) {
                CameraProfileIo.fromJson(root.getJSONObject("camera_profile"))
            } else {
                null
            }
            if (items.any { BenchTask.LANE_EVENTS in it.tasks }) {
                require(cam != null) { "lane_events task requires camera_profile" }
            }
            return BenchManifest(set, items, cam)
        }

        private fun parseItem(o: JSONObject, index: Int): BenchItem {
            val id = o.optString("id", "").trim()
            require(id.isNotEmpty()) { "items[$index]: missing field: id" }
            val file = o.optString("file", "").trim()
            require(file.isNotEmpty()) { "items[$index]: missing field: file" }
            require(o.has("tasks")) { "items[$index]: missing field: tasks" }
            val tasksArr = o.getJSONArray("tasks")
            require(tasksArr.length() > 0) { "items[$index]: tasks empty" }
            val tasks = ArrayList<BenchTask>(tasksArr.length())
            for (t in 0 until tasksArr.length()) {
                tasks.add(BenchTask.fromWire(tasksArr.getString(t)))
            }
            val fy = if (o.has("fy") && !o.isNull("fy")) o.getDouble("fy") else null
            val tMs = when {
                o.has("t_ms") && !o.isNull("t_ms") -> o.getLong("t_ms")
                else -> null
            }
            val rangeBoxes = ArrayList<BenchRangeBox>()
            if (o.has("range_boxes") && !o.isNull("range_boxes")) {
                val boxes = o.getJSONArray("range_boxes")
                for (b in 0 until boxes.length()) {
                    val box = boxes.getJSONObject(b)
                    val cls = box.optString("cls", "").trim()
                    require(cls.isNotEmpty()) { "items[$index].range_boxes[$b]: missing field: cls" }
                    require(box.has("x1") && box.has("y1") && box.has("x2") && box.has("y2")) {
                        "items[$index].range_boxes[$b]: missing box coords"
                    }
                    rangeBoxes.add(
                        BenchRangeBox(
                            cls = cls,
                            x1 = box.getDouble("x1"),
                            y1 = box.getDouble("y1"),
                            x2 = box.getDouble("x2"),
                            y2 = box.getDouble("y2"),
                        ),
                    )
                }
            }
            val vtBoxes = ArrayList<BenchVtBox>()
            if (o.has("vt_boxes") && !o.isNull("vt_boxes")) {
                val boxes = o.getJSONArray("vt_boxes")
                for (b in 0 until boxes.length()) {
                    val box = boxes.getJSONObject(b)
                    val cls = box.optString("cls", "").trim()
                    require(cls == "car" || cls == "truck") {
                        "items[$index].vt_boxes[$b]: cls must be car|truck"
                    }
                    require(box.has("x1") && box.has("y1") && box.has("x2") && box.has("y2")) {
                        "items[$index].vt_boxes[$b]: missing box coords"
                    }
                    vtBoxes.add(
                        BenchVtBox(
                            cls = cls,
                            x1 = box.getDouble("x1"),
                            y1 = box.getDouble("y1"),
                            x2 = box.getDouble("x2"),
                            y2 = box.getDouble("y2"),
                        ),
                    )
                }
            }
            if (BenchTask.RANGE in tasks) {
                require(o.has("range_boxes")) {
                    "items[$index]: range task requires range_boxes"
                }
                require(fy != null && fy > 0.0) {
                    "items[$index]: range task requires fy > 0"
                }
            }
            if (BenchTask.VTYPE in tasks) {
                require(o.has("vt_boxes")) {
                    "items[$index]: vtype task requires vt_boxes"
                }
            }
            if (BenchTask.LANE_EVENTS in tasks) {
                require(tMs != null) { "items[$index]: lane_events task requires t_ms" }
            }
            return BenchItem(id, file, tasks, fy, rangeBoxes, vtBoxes, tMs)
        }
    }
}
