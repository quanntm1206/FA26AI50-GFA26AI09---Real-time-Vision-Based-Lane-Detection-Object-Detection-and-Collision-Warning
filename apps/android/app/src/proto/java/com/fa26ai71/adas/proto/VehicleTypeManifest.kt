package com.fa26ai71.adas.proto

import org.json.JSONObject

data class VehicleTypeHeadSpec(
    val file: String,
    val sha256: String,
    val classes: List<String>,
)

data class VehicleTypeManifest(
    val imgsz: Int,
    val heads: Map<String, VehicleTypeHeadSpec>,
    val minBoxHeightPx: Double,
    val minConfidence: Map<String, Double>,
    val outputLabelMap: Map<String, Map<String, String>>,
    val preprocess: String,
) {
    fun thresholds(): VehicleTypeDecide.Thresholds =
        VehicleTypeDecide.Thresholds(
            minBoxHeightPx = minBoxHeightPx,
            minConfidence = minConfidence,
            outputLabelMap = outputLabelMap,
        )

    companion object {
        const val ASSET_PATH = "models/vehicle_type_manifest.json"

        fun parse(json: String): VehicleTypeManifest {
            val root = JSONObject(json)
            require(root.optString("schema") == "phone-vehicle-type-manifest-v1") {
                "unexpected vehicle type manifest schema"
            }
            val imgsz = root.optInt("imgsz", 224)
            val headsObj = root.getJSONObject("heads")
            val heads = HashMap<String, VehicleTypeHeadSpec>()
            val hit = headsObj.keys()
            while (hit.hasNext()) {
                val name = hit.next()
                val o = headsObj.getJSONObject(name)
                val classesArr = o.getJSONArray("classes")
                val classes = (0 until classesArr.length()).map { classesArr.getString(it) }
                heads[name] = VehicleTypeHeadSpec(
                    file = o.getString("file"),
                    sha256 = o.getString("sha256"),
                    classes = classes,
                )
            }
            val minConfObj = root.getJSONObject("min_confidence")
            val minConf = HashMap<String, Double>()
            val ck = minConfObj.keys()
            while (ck.hasNext()) {
                val k = ck.next()
                minConf[k] = minConfObj.getDouble(k)
            }
            val mapObj = root.optJSONObject("output_label_map") ?: JSONObject()
            val outMap = HashMap<String, Map<String, String>>()
            val mk = mapObj.keys()
            while (mk.hasNext()) {
                val head = mk.next()
                val inner = mapObj.getJSONObject(head)
                val m = HashMap<String, String>()
                val ik = inner.keys()
                while (ik.hasNext()) {
                    val from = ik.next()
                    m[from] = inner.getString(from)
                }
                outMap[head] = m
            }
            return VehicleTypeManifest(
                imgsz = imgsz,
                heads = heads,
                minBoxHeightPx = root.optDouble("min_box_height_px", 48.0),
                minConfidence = minConf,
                outputLabelMap = outMap,
                preprocess = root.optString("preprocess", "crop_v1"),
            )
        }
    }
}
