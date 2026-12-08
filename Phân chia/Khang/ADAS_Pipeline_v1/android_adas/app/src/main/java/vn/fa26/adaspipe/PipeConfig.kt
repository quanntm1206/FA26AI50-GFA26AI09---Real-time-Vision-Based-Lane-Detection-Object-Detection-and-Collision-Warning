package vn.fa26.adaspipe

import org.json.JSONObject
import java.io.File

/**
 * Parameters of one run. Written by `scripts/07_phone_run.py` from config.yaml + the A73 camera profile
 * (single source of truth with the Python pipeline) and pushed next to the models.
 */
class PipeConfig(j: JSONObject) {
    val fx = j.getDouble("fx")
    val fy = j.getDouble("fy")
    val cx = j.getDouble("cx")
    val frameW = j.getInt("frame_w")
    val frameH = j.getInt("frame_h")
    val fpsOut = j.getDouble("fps")

    val imgsz = j.getJSONObject("detector").getInt("imgsz")
    val conf = j.getJSONObject("detector").getDouble("conf")
    val nmsIou = j.getJSONObject("detector").optDouble("nms_iou", 0.7)
    val names: List<String> = j.getJSONObject("detector").getJSONArray("names").let { a -> List(a.length()) { a.getString(it) } }
    val keep: Set<String> = j.getJSONObject("detector").getJSONArray("keep_classes").let { a -> (0 until a.length()).map { a.getString(it) }.toSet() }
    val vnRemap = j.getJSONObject("detector").getBoolean("vn_remap")

    val tracker = j.getJSONObject("tracker")
    val hEff: Map<String, Double> = j.getJSONObject("h_eff").let { o -> o.keys().asSequence().associateWith { o.getDouble(it) } }
    // Lateral X keeps its own priors (protocol_e1c_corridor.json); configs without the key use h_eff, as before.
    val hLateral: Map<String, Double> = j.optJSONObject("h_lateral")?.let { o -> o.keys().asSequence().associateWith { o.getDouble(it) } } ?: hEff

    private val t = j.getJSONObject("ttc")
    val window = t.getInt("window")
    val warnS = t.getDouble("warn_s")
    val criticalS = t.getDouble("critical_s")
    val minClosing = t.getDouble("min_closing_mps")

    val halfWidthM = j.getJSONObject("corridor").getDouble("half_width_m")
    val markingEvery = j.getJSONObject("lane").getInt("marking_every")

    private val e = j.getJSONObject("ego")
    val speedGateKmh = e.getDouble("speed_gate_kmh")
    val thwMinSpeed = e.getDouble("thw_min_speed_mps")

    companion object {
        fun load(f: File) = PipeConfig(JSONObject(f.readText()))
    }
}
