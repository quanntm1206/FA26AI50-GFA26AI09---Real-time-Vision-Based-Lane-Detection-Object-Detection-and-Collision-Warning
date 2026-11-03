package com.fa26ai71.adas.proto

import org.json.JSONObject
import kotlin.math.sqrt

data class ClassSizePrior(val heightM: Double, val sigmaM: Double)

data class RangeEstimate(val rangeM: Double, val sigmaM: Double)

class RangeSizePrior(
    private val classes: Map<String, ClassSizePrior>,
    private val vehicleTypes: Map<String, ClassSizePrior> = emptyMap(),
) {
    companion object {
        /** A73 fy=2663.16 px at 4000 px width; scale by frame_width/4000 for 16:9 crops. */
        const val REF_FY = 2663.16
        const val REF_WIDTH = 4000.0

        /** From geodepth/depth/residual.py */
        const val EDGE_PX = 2.0

        /** geodepth FusionEngine min_type_box_px */
        const val MIN_TYPE_BOX_PX = 48.0

        private val ALIASES = mapOf(
            "pedestrian" to "person",
            "rider" to "person",
        )

        fun fromJson(text: String): RangeSizePrior {
            val root = JSONObject(text)
            val cls = root.getJSONObject("classes")
            val map = HashMap<String, ClassSizePrior>()
            val keys = cls.keys()
            while (keys.hasNext()) {
                val name = keys.next()
                val o = cls.getJSONObject(name)
                if (o.isNull("height_m") || o.isNull("sigma_m")) continue
                val height = o.optDouble("height_m", Double.NaN)
                val sigma = o.optDouble("sigma_m", Double.NaN)
                if (height.isNaN() || sigma.isNaN() || height <= 0.0 || sigma <= 0.0) continue
                map[name] = ClassSizePrior(height, sigma)
            }
            require(map.isNotEmpty()) { "size prior classes empty after parse" }

            val vtMap = HashMap<String, ClassSizePrior>()
            if (root.has("vehicle_types") && !root.isNull("vehicle_types")) {
                val vt = root.getJSONObject("vehicle_types")
                val vk = vt.keys()
                while (vk.hasNext()) {
                    val name = vk.next()
                    val o = vt.getJSONObject(name)
                    if (o.isNull("height_m") || o.isNull("sigma_m")) continue
                    val height = o.optDouble("height_m", Double.NaN)
                    val sigma = o.optDouble("sigma_m", Double.NaN)
                    if (height.isNaN() || sigma.isNaN() || height <= 0.0 || sigma <= 0.0) continue
                    vtMap[name] = ClassSizePrior(height, sigma)
                }
            }
            return RangeSizePrior(map, vtMap)
        }

        fun fyForFrameWidth(frameWidth: Int, overrideFy: Double? = null): Double {
            if (overrideFy != null && overrideFy > 0.0) return overrideFy
            return REF_FY * (frameWidth / REF_WIDTH)
        }

        fun touchesEdge(
            x1: Double,
            y1: Double,
            x2: Double,
            y2: Double,
            imageW: Int,
            imageH: Int,
        ): Boolean {
            if (imageW <= 0 || imageH <= 0) return true
            return x1 <= EDGE_PX || y1 <= EDGE_PX ||
                x2 >= imageW - EDGE_PX || y2 >= imageH - EDGE_PX
        }
    }

    fun priorFor(className: String): ClassSizePrior? {
        val key = ALIASES[className] ?: className
        return classes[key] ?: classes[className]
    }

    fun vehicleTypePrior(label: String): ClassSizePrior? = vehicleTypes[label]

    fun estimate(
        className: String,
        boxHeightPx: Double,
        fy: Double,
        bumperOffsetM: Double = 1.6,
    ): RangeEstimate? {
        if (boxHeightPx <= 1.0) return null
        val prior = priorFor(className) ?: return null
        return rangeFromHeight(prior.heightM, prior.sigmaM, boxHeightPx, fy, bumperOffsetM)
    }

    /**
     * Port of geodepth `FusionEngine._height_prior` then the same range formula as [estimate].
     * Type blend is usable only when [vehicleType] label is in the class's allowed type labels
     * and in `vehicle_types`, 0≤conf≤1, box h ≥ 48, and the box does not touch the image edge.
     */
    fun estimateWithType(
        className: String,
        boxHeightPx: Double,
        fy: Double,
        vehicleType: Pair<String, Double>?,
        bumperOffsetM: Double = 1.6,
        boxX1: Double = Double.NaN,
        boxY1: Double = Double.NaN,
        boxX2: Double = Double.NaN,
        boxY2: Double = Double.NaN,
        imageW: Int = 0,
        imageH: Int = 0,
    ): RangeEstimate? {
        if (boxHeightPx <= 1.0) return null
        val clsEntry = priorFor(className) ?: return null
        val label = vehicleType?.first
        val conf = vehicleType?.second
        val allowed = VehicleTypeDecide.TYPE_LABELS_FOR_CLASS[className].orEmpty()
        val usable = label != null && conf != null &&
            label in allowed &&
            label in vehicleTypes &&
            conf.isFinite() && conf in 0.0..1.0 &&
            boxHeightPx >= MIN_TYPE_BOX_PX &&
            !boxX1.isNaN() && !boxY1.isNaN() && !boxX2.isNaN() && !boxY2.isNaN() &&
            !touchesEdge(boxX1, boxY1, boxX2, boxY2, imageW, imageH)
        val (hM, sM) = if (usable) {
            val t = vehicleTypes[label]!!
            val w = conf!!
            val mu = w * t.heightM + (1.0 - w) * clsEntry.heightM
            val second = w * (t.sigmaM * t.sigmaM + t.heightM * t.heightM) +
                (1.0 - w) * (clsEntry.sigmaM * clsEntry.sigmaM + clsEntry.heightM * clsEntry.heightM)
            mu to sqrt(maxOf(second - mu * mu, 1e-12))
        } else {
            clsEntry.heightM to clsEntry.sigmaM
        }
        return rangeFromHeight(hM, sM, boxHeightPx, fy, bumperOffsetM)
    }

    private fun rangeFromHeight(
        heightM: Double,
        sigmaM: Double,
        boxHeightPx: Double,
        fy: Double,
        bumperOffsetM: Double,
    ): RangeEstimate {
        val rangeCam = fy * heightM / boxHeightPx
        val range = (rangeCam - bumperOffsetM).coerceAtLeast(0.0)
        val sigma = rangeCam * sqrt(
            (sigmaM / heightM) * (sigmaM / heightM) +
                (2.0 / boxHeightPx) * (2.0 / boxHeightPx),
        )
        return RangeEstimate(range, sigma)
    }
}
