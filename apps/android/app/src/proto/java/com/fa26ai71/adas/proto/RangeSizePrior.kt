package com.fa26ai71.adas.proto

import org.json.JSONObject
import kotlin.math.sqrt

data class ClassSizePrior(val heightM: Double, val sigmaM: Double)

data class RangeEstimate(val rangeM: Double, val sigmaM: Double)

class RangeSizePrior(private val classes: Map<String, ClassSizePrior>) {
    companion object {
        /** A73 fy=2663.16 px at 4000 px width; scale by frame_width/4000 for 16:9 crops. */
        const val REF_FY = 2663.16
        const val REF_WIDTH = 4000.0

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
            return RangeSizePrior(map)
        }

        fun fyForFrameWidth(frameWidth: Int, overrideFy: Double? = null): Double {
            if (overrideFy != null && overrideFy > 0.0) return overrideFy
            return REF_FY * (frameWidth / REF_WIDTH)
        }
    }

    fun priorFor(className: String): ClassSizePrior? {
        val key = ALIASES[className] ?: className
        return classes[key] ?: classes[className]
    }

    fun estimate(
        className: String,
        boxHeightPx: Double,
        fy: Double,
        bumperOffsetM: Double = 1.6,
    ): RangeEstimate? {
        if (boxHeightPx <= 1.0) return null
        val prior = priorFor(className) ?: return null
        val rangeCam = fy * prior.heightM / boxHeightPx
        val range = (rangeCam - bumperOffsetM).coerceAtLeast(0.0)
        val sigma = rangeCam * sqrt(
            (prior.sigmaM / prior.heightM) * (prior.sigmaM / prior.heightM) +
                (2.0 / boxHeightPx) * (2.0 / boxHeightPx),
        )
        return RangeEstimate(range, sigma)
    }
}
