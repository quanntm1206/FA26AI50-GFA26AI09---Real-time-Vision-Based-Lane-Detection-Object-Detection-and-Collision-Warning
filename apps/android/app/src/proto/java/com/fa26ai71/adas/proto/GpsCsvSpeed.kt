package com.fa26ai71.adas.proto

data class GpsSpeedSample(
    val videoMs: Double,
    val speedMps: Double,
    val speedAccMps: Double?,
    /** amendment 59 (S12): position and course of the fix, from the optional columns lat, lon, bearing_deg; null = column absent / empty. */
    val lat: Double? = null,
    val lon: Double? = null,
    val bearingDeg: Double? = null,
)

class GpsCsvSpeed(private val samples: List<GpsSpeedSample>) {
    companion object {
        fun parse(text: String): GpsCsvSpeed {
            val lines = text.lineSequence().filter { it.isNotBlank() }.toList()
            if (lines.isEmpty()) return GpsCsvSpeed(emptyList())
            val header = lines.first().split(",").map { it.trim() }
            val idx = header.withIndex().associate { it.value to it.index }
            fun col(name: String): Int = idx[name] ?: -1
            val iVideo = col("video_ms")
            val iSpeed = col("speed_mps")
            val iAcc = col("speed_acc_mps")
            val iLat = col("lat")
            val iLon = col("lon")
            val iBrg = col("bearing_deg")
            val out = ArrayList<GpsSpeedSample>()
            for (line in lines.drop(1)) {
                val p = line.split(",")
                if (iVideo < 0 || iSpeed < 0 || iVideo >= p.size || iSpeed >= p.size) continue
                val video = p[iVideo].toDoubleOrNull() ?: continue
                val speed = p[iSpeed].toDoubleOrNull() ?: continue
                val acc = if (iAcc >= 0 && iAcc < p.size) p[iAcc].toDoubleOrNull() else null
                fun opt(i: Int): Double? = if (i >= 0 && i < p.size) p[i].trim().toDoubleOrNull() else null
                out += GpsSpeedSample(video, speed, acc, opt(iLat), opt(iLon), opt(iBrg))
            }
            out.sortBy { it.videoMs }
            return GpsCsvSpeed(out)
        }
    }

    val size: Int get() = samples.size

    fun samples(): List<GpsSpeedSample> = samples

    /** amendment 59 (S12): the samples with a position, for [OsmRoadIndex.matchAll]; empty when the csv has no lat / lon columns. */
    fun roadFixes(): List<RoadFix> = samples.mapNotNull { s ->
        val la = s.lat; val lo = s.lon
        if (la == null || lo == null) null else RoadFix(s.videoMs, la, lo, s.bearingDeg, s.speedMps)
    }

    fun at(videoMs: Double, maxGapMs: Double = 1500.0): GpsSpeedSample? {
        if (samples.isEmpty()) return null
        // nearest within gap
        val best = samples.minByOrNull { kotlin.math.abs(it.videoMs - videoMs) } ?: return null
        if (kotlin.math.abs(best.videoMs - videoMs) > maxGapMs) return null
        return best
    }
}
